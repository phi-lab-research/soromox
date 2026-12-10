"""GVS state recurrences composed with shared dynamics differentiation."""

from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp

from soromox.execution.inertia_solvers import dispatch_inertia_solver
from soromox.systems import _dynamics, _inertia_derivatives
from soromox.systems.gvs import _dynamics as spatial
from soromox.utils._linear_action import linear_action


def terms_jvp(
    primals: _dynamics.TermsPrimals, tangents: _dynamics.TermsTangents
) -> tuple[_dynamics.Terms, _dynamics.Terms]:
    """Return dynamics terms and their directional derivatives.

    Args:
        primals: GVS model, configuration, and generalized velocity.
        tangents: Corresponding directions, with ``None`` for inactive inputs.

    Returns:
        Dynamics terms and their directional derivatives.
    """
    robot = primals[0]
    action = (
        robot._dynamics_terms_with_state_pushforward
        if robot._supports_analytical_inertia()
        else None
    )
    return _dynamics.terms_jvp(primals, tangents, state_action=action)


def _prepared_state_action(residuals, dq, dqd):
    """Apply one inertial state direction using prepared local motion.

    Args:
        residuals: Model, state, solved acceleration, prepared primal node operators,
            indices, inertias, and local directional callable.
        dq: Configuration direction, shape (num_coordinates,).
        dqd: Velocity direction, shape (num_velocities,).

    Returns:
        Inertial-effort direction, shape (num_velocities,).
    """
    model, q, qd, acceleration, primal, indices, inertias, local_action = residuals
    directions = local_action(dq, dqd)[0][1::2]
    local = tuple(
        value for pair in zip(primal, directions, strict=True) for value in pair
    )
    return _inertia_derivatives.dynamics_pushforward(
        model, q, qd, dq, dqd, acceleration, prepared=(local, indices, inertias)
    )[1][:, 0]


def _prepared_state_pullback(residuals, cotangent):
    """Evaluate the analytical reverse recurrence for one effort cotangent.

    Args:
        residuals: Model, state, solved acceleration, prepared primal node operators,
            indices, inertias, and local directional callable.
        cotangent: Generalized inertial-effort cotangent, shape (num_velocities,).

    Returns:
        Configuration and velocity cotangents in the scalar linear-action layout.
    """
    return _inertia_derivatives._scalar_inertial_state_pullback(
        residuals[:4], cotangent
    )


def _prepared_state_columns(residuals, dq, dqd):
    """Assemble shared blocks for multiple inertial state directions.

    Args:
        residuals: Model, state, solved acceleration, prepared primal node operators,
            indices, inertias, and local directional callable.
        dq: Configuration directions, shape (num_coordinates, columns).
        dqd: Velocity directions, shape (num_velocities, columns).

    Returns:
        Inertial-effort direction columns, shape (num_velocities, columns).
    """
    model, q, qd, acceleration, *_ = residuals
    return _inertia_derivatives._column_inertial_action(
        (model, q, qd, acceleration), dq, dqd
    )


def _prepare_forward_motion(model, q, qd, dq, dqd):
    """Prepare local motion once for primal forces and analytical directions.

    Args:
        model: GVS model and its physical parameters.
        q: Configuration, shape (num_coordinates,).
        qd: Generalized velocity, shape (num_velocities,).
        dq: Configuration direction with the same shape as q.
        dqd: Velocity direction with the same shape as qd.

    Returns:
        Node operators, initial root motion, and a callable mapping acceleration to the
        inertial-effort state direction.
    """
    # The analytical node rule is already linear in its direction arguments.
    # Linearizing only those arguments separates its reusable primal operands
    # from the directional work, without differentiating the state kinematics.
    prepared, local_action = jax.linearize(
        lambda dq, dqd: model._recursive_state_pushforward_nodes(q, qd, dq, dqd),
        jnp.zeros_like(q),
        jnp.zeros_like(qd),
    )
    local, indices, inertias = prepared
    motion, base, _ = _inertia_derivatives.root_state(
        model, q, qd, jnp.zeros_like(qd), dq[:, None], dqd[:, None]
    )
    velocity, bias, gravity, *_ = motion
    base_j = jnp.zeros((6, model.num_velocities), dtype=q.dtype)
    if model.floating_base:
        base_j = base_j.at[:, :6].set(base)
    nodes = spatial._Nodes(local[0], local[2], local[4], local[6], indices, inertias)
    initial = (base_j, velocity, bias, gravity)

    def action(acceleration):
        # Keep the complete directional calculation inside the dispatch boundary:
        # a batched transpose can then select column assembly without propagating
        # zero cotangents through an unused scalar preparation graph.
        """Apply the prepared inertial state direction at a solved acceleration.

        Args:
            acceleration: Generalized acceleration held fixed in the state derivative,
                shape (nv,).

        Returns:
            Directional derivative of M(q) @ acceleration + c(q, qd) + g(q), shape
            (nv,).
        """
        return linear_action(
            _prepared_state_action,
            _prepared_state_columns,
            (model, q, qd, acceleration, local[::2], indices, inertias, local_action),
            (dq[:, None], dqd[:, None]),
            model.num_velocities,
            scalar_transpose=_prepared_state_pullback,
        )[:, 0]

    return nodes, initial, action


def _prepare_forward_state_action(model, q, qd, dq, dqd):
    """Compose dense dynamics terms with a prepared state-direction action.

    Args:
        model: GVS model and its physical parameters.
        q: Configuration, shape (num_coordinates,).
        qd: Generalized velocity, shape (num_velocities,).
        dq: Configuration direction with the same shape as q.
        dqd: Velocity direction with the same shape as qd.

    Returns:
        The tuple (mass, convective force, gravity force) and an acceleration-to-
        direction callable.
    """
    nodes, initial, action = _prepare_forward_motion(model, q, qd, dq, dqd)
    return spatial._assemble_prepared(model, nodes, initial), action


def _spatial_forward_jvp(primals, tangents, prepared=None):
    """Differentiate forward dynamics using spatial block elimination.

    Args:
        primals: Model, time, packed state, and optional actuation arguments.
        tangents: Corresponding directions, with None for inactive inputs.
        prepared: Optional nodes, root motion, and inertial-direction callable shared
            across platform branches.

    Returns:
        Packed state derivative and its direction, each with the same shape as the input
        state.
    """
    model, _, y, args = primals
    dmodel, _, dy, dargs = tangents
    if _dynamics.has_tangent(dmodel):
        return eqx.filter_jvp(spatial.forward_dynamics, primals, tangents)
    q, qd, auxiliary = model.split_state(y)
    dq, dqd, _ = (None, None, None) if dy is None else model.split_state(dy)
    if dy is None:
        nodes, initial, _ = spatial._prepare(model, q, qd)

        def action(acceleration):
            """Return the inactive inertial state contribution.

            Args:
                acceleration: Solved generalized acceleration used to select shape and
                    dtype.

            Returns:
                A zero inertial-effort direction with the same shape as acceleration.
            """
            return jnp.zeros_like(acceleration)
    else:
        nodes, initial, action = (
            _prepare_forward_motion(model, q, qd, dq, dqd)
            if prepared is None
            else prepared
        )
    u, external = model._actuation_inputs(args, y.dtype)
    du = None if dargs is None else dargs[0]
    dext = dargs[1] if dargs is not None and len(dargs) == 2 else None
    force, dforce = _dynamics.applied_force_jvp(
        (model, q, qd, u, external), (dmodel, dq, dqd, du, dext)
    )
    solve = spatial.prepare_articulated_solver(model, nodes, initial)
    acceleration = solve(force - spatial.inertial_bias(model, nodes, initial))
    da = solve(dforce - action(acceleration))
    qdot, dqdot = eqx.filter_jvp(
        lambda m, q, v: m.configuration_derivative(q, v),
        (model, q, qd),
        (dmodel, dq, dqd),
    )
    return (
        model.pack_state(qdot, acceleration, jnp.zeros_like(auxiliary)),
        model.pack_state(
            _dynamics.instantiate(dqdot, qdot), da, jnp.zeros_like(auxiliary)
        ),
    )


def forward_dynamics_jvp(
    primals: _dynamics.ForwardPrimals, tangents: _dynamics.ForwardTangents
) -> tuple[jax.Array, jax.Array]:
    """Compose inertial state directions with force and input directions.

    Args:
        primals: GVS model, time, packed state, and optional actuation inputs.
        tangents: Corresponding directions, with ``None`` for inactive inputs.

    Returns:
        Packed state derivative and its direction, sharing an inertia solve.
    """
    if primals[0]._supports_analytical_inertia():
        prepared = None
        if tangents[2] is not None and not _dynamics.has_tangent(tangents[0]):
            q, qd, _ = primals[0].split_state(primals[2])
            dq, dqd, _ = primals[0].split_state(tangents[2])
            prepared = _prepare_forward_motion(primals[0], q, qd, dq, dqd)
        return dispatch_inertia_solver(
            primals[0],
            spatial=lambda: _spatial_forward_jvp(primals, tangents, prepared),
            dense=lambda: _dense_forward_jvp(primals, tangents, prepared),
            backend="jax",
        )
    return _dense_forward_jvp(primals, tangents)


def _dense_forward_jvp(primals, tangents, prepared=None):
    """Compose the dense dynamics derivative rule for accelerator execution.

    Args:
        primals: Model, time, packed state, and optional actuation arguments.
        tangents: Corresponding directions, with None for inactive inputs.
        prepared: Optional nodes, root motion, and inertial-direction callable shared
            across platform branches.

    Returns:
        Packed state derivative and its direction, each with the same shape as the input
        state.
    """

    def prepare(q, qd, dq, dqd):
        """Reuse or prepare the dense terms and state action.

        Args:
            q: Configuration, shape (num_coordinates,).
            qd: Generalized velocity, shape (num_velocities,).
            dq: Configuration direction with the same shape as q.
            dqd: Velocity direction with the same shape as qd.

        Returns:
            Dense mass, convective and gravity terms, paired with the acceleration-to-
            direction callable.
        """
        if prepared is None:
            return _prepare_forward_state_action(primals[0], q, qd, dq, dqd)
        nodes, initial, action = prepared
        return spatial._assemble_prepared(primals[0], nodes, initial), action

    return _dynamics.forward_dynamics_jvp(
        primals,
        tangents,
        terms_action=terms_jvp,
        prepare_state_action=(
            prepare if primals[0]._supports_analytical_inertia() else None
        ),
        inertial_state_action=partial(
            _dynamics.inertial_state_action,
            primals[0]._inertial_force_state_pushforward,
        ),
    )


def inverse_dynamics_jvp(
    primals: _dynamics.InversePrimals, tangents: _dynamics.InverseTangents
) -> tuple[jax.Array, jax.Array]:
    """Compose inertial state directions with passive-force directions.

    Args:
        primals: GVS model, configuration, velocity, and acceleration.
        tangents: Corresponding directions, with ``None`` for inactive inputs.

    Returns:
        Required generalized effort and its direction.
    """
    return _dynamics.inverse_dynamics_jvp(
        primals,
        tangents,
        inertial_effort_action=partial(
            _inertia_derivatives.inertial_force_pushforward, primals[0]
        ),
    )
