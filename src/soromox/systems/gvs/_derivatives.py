"""GVS state recurrences composed with shared dynamics differentiation."""

from functools import partial

import jax
import jax.numpy as jnp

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
    """Apply a single direction using the motion already needed for mass assembly."""
    model, q, qd, acceleration, primal, indices, inertias, local_action = residuals
    directions = local_action(dq, dqd)[0][1::2]
    local = tuple(
        value for pair in zip(primal, directions, strict=True) for value in pair
    )
    return _inertia_derivatives.dynamics_pushforward(
        model, q, qd, dq, dqd, acceleration, prepared=(local, indices, inertias)
    )[1][:, 0]


def _prepared_state_pullback(residuals, cotangent):
    """Retain the shared analytical reverse recurrence for single pullbacks."""
    return _inertia_derivatives._scalar_inertial_state_pullback(
        residuals[:4], cotangent
    )


def _prepared_state_columns(residuals, dq, dqd):
    """Full Jacobians share derivative blocks instead of batching scalar sweeps."""
    model, q, qd, acceleration, *_ = residuals
    return _inertia_derivatives._column_inertial_action(
        (model, q, qd, acceleration), dq, dqd
    )


def _prepare_forward_state_action(model, q, qd, dq, dqd):
    """Evaluate local motion once for both primal terms and inertial directions."""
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
    terms = spatial._assemble_prepared(model, nodes, (base_j, velocity, bias, gravity))

    def action(acceleration):
        # Keep the complete directional calculation inside the dispatch boundary:
        # a batched transpose can then select column assembly without propagating
        # zero cotangents through an unused scalar preparation graph.
        return linear_action(
            _prepared_state_action,
            _prepared_state_columns,
            (model, q, qd, acceleration, local[::2], indices, inertias, local_action),
            (dq[:, None], dqd[:, None]),
            model.num_velocities,
            scalar_transpose=_prepared_state_pullback,
        )[:, 0]

    return terms, action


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
    return _dynamics.forward_dynamics_jvp(
        primals,
        tangents,
        terms_action=terms_jvp,
        prepare_state_action=(
            partial(_prepare_forward_state_action, primals[0])
            if primals[0]._supports_analytical_inertia()
            else None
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
