"""Spatial forward dynamics and implicit derivatives for PCS."""

import equinox as eqx
import jax
import jax.numpy as jnp

from soromox.execution.jax import _dynamics as shared
from soromox.systems import _articulated
from soromox.systems import _inertia_derivatives as inertial
from soromox.systems.components.inertia import spatial_mass_action
from soromox.systems.gvs import _derivatives as derivatives
from soromox.systems.gvs import _dynamics as spatial
from soromox.utils._linear_action import linear_action
from soromox.utils.lie_algebra import se3


def prepare(model, q, v):
    """Prepare PCS node operators in body coordinates.

    Args:
        model: PCS model.
        q: Configuration vector.
        v: Generalized velocity vector.

    Returns:
        Nodes and initial root motion.
    """
    omega, basis, indices, inertias = model._inertial_motion_nodes(q)
    local_velocities = jnp.pad(v, (0, 1))[indices]

    def local(twist, motion_basis, velocity):
        """Share the exponential and tangent calculations for one affine PCS cell."""
        twist_rate = motion_basis @ velocity
        pose, tangent, tangent_rate = (
            se3._exp_with_left_jacobian_and_directional_derivative(
                twist, twist_rate, model.global_eps, model.tangent_eps
            )
        )
        inverse_adjoint = se3.adjoint_inverse(pose)
        subspace = inverse_adjoint @ (tangent @ motion_basis)
        return (
            inverse_adjoint,
            subspace,
            subspace @ velocity,
            inverse_adjoint @ (tangent_rate @ twist_rate),
        )

    nodes = spatial._Nodes(
        *jax.vmap(local)(omega, basis, local_velocities), indices, inertias
    )
    base_jacobian = jnp.zeros((6, v.size), dtype=q.dtype)
    if model.floating_base:
        base, base_bias, base_velocity, base_gravity = (
            model._floating_base_body_kinematics(q, v)
        )
        base_jacobian = base_jacobian.at[:, :6].set(base)
    else:
        base_bias = base_velocity = jnp.zeros(6, dtype=q.dtype)
        base_gravity = se3.adjoint_inverse(model.g0) @ model.g
    return nodes, (base_jacobian, base_velocity, base_bias, base_gravity)


def backward(model, nodes, own, bj):
    """Accumulate and project spatial wrenches.

    Args:
        model: PCS model.
        nodes: Prepared body operators.
        own: Node wrench columns.
        bj: Root body velocity map.

    Returns:
        Generalized effort columns.
    """

    def step(child, inputs):
        """Accumulate a child wrench.

        Args:
            child: Downstream wrench columns.
            inputs: Inverse adjoint and local wrench.

        Returns:
            Parent wrench and accumulated node wrench.
        """
        x, w = inputs
        total = child + w
        return x.T @ total, total

    root, totals = jax.lax.scan(
        step, jnp.zeros_like(own[0]), (nodes.inverse_adjoints, own), reverse=True
    )
    return model._project_inertial_wrenches(
        nodes.subspaces, totals, root, bj, nodes.indices
    )


def bias(model, nodes, initial):
    """Evaluate convective and gravitational effort.

    Args:
        model: PCS model.
        nodes: Prepared body operators.
        initial: Root Jacobian, velocity, bias, and gravity.

    Returns:
        Generalized inertial bias vector.
    """
    _, v, b, g = spatial._motion(nodes, initial, mass=False)
    momentum = spatial_mass_action(nodes.inertias, v)
    wrench = spatial_mass_action(nodes.inertias, b - g) + jax.vmap(
        se3.coadjoint_action
    )(v, momentum)
    return backward(model, nodes, wrench[..., None], initial[0])[:, 0]


def solver(model, nodes, initial):
    """Prepare local factors and an implicitly differentiated solve.

    Args:
        model: PCS model.
        nodes: Prepared body operators and inertias.
        initial: Root motion tuple.

    Returns:
        Callable solving force vectors or columns.
    """
    # Solve for base accelerations in body coordinates. Keeping the root inertia
    # independent of the base quaternion avoids cancellation in its derivatives.
    base_rotation = initial[0][:, :6] if model.floating_base else None
    base_jacobian = initial[0]
    if base_rotation is not None:
        base_jacobian = base_jacobian.at[:, :6].set(
            jnp.eye(6, dtype=base_rotation.dtype)
        )

    ends = model._segment_dof_ends
    widths = [b - a for a, b in zip((0, *ends[:-1]), ends, strict=True)]
    counts = [nodes.indices.shape[0] // model.num_segments] * model.num_segments
    factored = _articulated.factor(model, nodes, base_jacobian, widths, counts)

    def action(a):
        """Apply the physical inertia equation.

        Args:
            a: Generalized acceleration.

        Returns:
            Generalized inertial effort.
        """

        def step(parent, inputs):
            """Propagate spatial acceleration.

            Args:
                parent: Parent spatial acceleration.
                inputs: Inverse adjoint, local subspace, and coordinate indices.

            Returns:
                Node acceleration as carry and output.
            """
            x, s, ids = inputs
            value = x @ parent + s @ jnp.take(a, ids, mode="fill", fill_value=0)
            return value, value

        _, acc = jax.lax.scan(
            step,
            base_jacobian @ a,
            (nodes.inverse_adjoints, nodes.subspaces, nodes.indices),
        )
        return backward(
            model,
            nodes,
            spatial_mass_action(nodes.inertias, acc)[..., None],
            base_jacobian,
        )[:, 0]

    def solve(rhs):
        """Solve an inertia system using shared factors.

        Args:
            rhs: Generalized force vector or matrix.

        Returns:
            Acceleration with the same shape as rhs.
        """
        if rhs.ndim == 2:
            return jax.vmap(solve, in_axes=1, out_axes=1)(rhs)
        if base_rotation is not None:
            rhs = rhs.at[:6].set(base_rotation @ rhs[:6])
        acceleration = jax.lax.custom_linear_solve(
            action, rhs, solve=lambda _, b: factored(b), symmetric=True
        )
        if base_rotation is not None:
            acceleration = acceleration.at[:6].set(base_rotation.T @ acceleration[:6])
        return acceleration

    return solve


def forward(model, t, y, args=None):
    """Evaluate PCS forward dynamics with spatial block elimination.

    Args:
        model: PCS model.
        t: Time accepted by the dynamics interface.
        y: Packed state.
        args: Optional control and external effort tuple.

    Returns:
        Packed state derivative.
    """
    q, v, aux = model.split_state(y)
    u, external = model._actuation_inputs(args, y.dtype)
    nodes, initial = prepare(model, q, v)
    a = solver(model, nodes, initial)(
        model._applied_force(q, v, u, external) - bias(model, nodes, initial)
    )
    return model.pack_state(
        model.configuration_derivative(q, v), a, jnp.zeros_like(aux)
    )


def _orientation_bias(residuals, quaternion):
    """Evaluate body-frame inertial bias with only the base orientation varied."""
    model, nodes, q, v = residuals
    _, root_bias, velocity, gravity = model._floating_base_body_kinematics(
        q.at[:4].set(quaternion), v
    )
    base_j = (
        jnp.zeros((6, v.size), dtype=q.dtype).at[:, :6].set(jnp.eye(6, dtype=q.dtype))
    )
    return bias(model, nodes, (base_j, velocity, root_bias, gravity))


def _orientation_bias_direction(residuals, direction):
    """Differentiate the bias recurrence for one quaternion direction."""
    return jax.jvp(
        lambda quaternion: _orientation_bias(residuals, quaternion),
        (residuals[2][:4],),
        (direction,),
    )[1]


def _orientation_bias_columns(residuals, directions):
    """Share four quaternion columns across batched state directions."""
    jacobian = jax.jacfwd(lambda quaternion: _orientation_bias(residuals, quaternion))(
        residuals[2][:4]
    )
    return jacobian @ directions


def _orientation_bias_pullback(residuals, cotangent):
    """Transpose only the bias recurrence for one force cotangent."""
    return jax.vjp(
        lambda quaternion: _orientation_bias(residuals, quaternion), residuals[2][:4]
    )[1](cotangent)


def jvp(primals, tangents):
    """Compose inertial state actions with shared spatial solve factors.

    Floating-base orientation directions differentiate the body-frame bias and
    rotation maps; the body inertia is independent of the base quaternion.
    Parameter directions retain AD through the selected forward implementation.

    Args:
        primals: Model, time, state, and actuation tuple.
        tangents: Corresponding filtered directions.

    Returns:
        Packed state derivative and its direction.
    """
    model, _, y, args = primals
    dm, _, dy, dargs = tangents
    if shared.has_tangent(dm):
        return eqx.filter_jvp(forward, primals, tangents)
    q, v, aux = model.split_state(y)
    dq, dv, _ = (None, None, None) if dy is None else model.split_state(dy)
    if dy is None:
        nodes, initial = prepare(model, q, v)

        def action(a):
            """Return the inactive inertial state direction."""
            return jnp.zeros_like(a)
    else:
        # Treat orientation in the body equation below, where the inertia has
        # no quaternion derivative. Keep all other directions in the recurrence.
        inertia_dq = dq.at[:4].set(0) if model.floating_base else dq
        nodes, initial, action = derivatives._prepare_forward_motion(
            model, q, v, inertia_dq, dv
        )
    u, external = model._actuation_inputs(args, y.dtype)
    du = None if dargs is None else dargs[0]
    de = dargs[1] if dargs is not None and len(dargs) == 2 else None
    force, force_direction = shared.applied_force_jvp(
        (model, q, v, u, external), (dm, dq, dv, du, de)
    )
    if model.floating_base:
        rotation = initial[0][:, :6]
        body_j = initial[0].at[:, :6].set(jnp.eye(6, dtype=q.dtype))
        body_initial = (body_j, *initial[1:])
        solve = solver(model, nodes, body_initial)
        body_force = force.at[:6].set(rotation @ force[:6])
        body_acceleration = solve(body_force - bias(model, nodes, body_initial))
        acceleration = body_acceleration.at[:6].set(rotation.T @ body_acceleration[:6])
        other_direction = action(acceleration)
        other_direction = other_direction.at[:6].set(rotation @ other_direction[:6])
        rotation_direction = jnp.zeros_like(rotation)
        orientation_bias = jnp.zeros_like(force)
        if dq is not None:
            angular_direction = inertial._quaternion_rotation_jacobian(q[:4]) @ dq[:4]
            rotation_direction = (
                -se3.small_adjoint(
                    jnp.concatenate((angular_direction, jnp.zeros(3, dtype=q.dtype)))
                )
                @ rotation
            )
            orientation_bias = linear_action(
                _orientation_bias_direction,
                _orientation_bias_columns,
                (model, nodes, q, v),
                (dq[:4, None],),
                v.size,
                scalar_transpose=_orientation_bias_pullback,
            )[:, 0]
        body_force_direction = force_direction.at[:6].set(
            rotation @ force_direction[:6] + rotation_direction @ force[:6]
        )
        # Differentiating the body equation avoids subtracting large rotated
        # inertia terms to recover the much smaller orientation contribution.
        body_direction = solve(
            body_force_direction - other_direction - orientation_bias
        )
        acceleration_direction = body_direction.at[:6].set(
            rotation.T @ body_direction[:6]
            + rotation_direction.T @ body_acceleration[:6]
        )
    else:
        solve = solver(model, nodes, initial)
        acceleration = solve(force - bias(model, nodes, initial))
        acceleration_direction = solve(force_direction - action(acceleration))
    qdot, dqdot = eqx.filter_jvp(
        lambda m, q, v: m.configuration_derivative(q, v), (model, q, v), (dm, dq, dv)
    )
    return model.pack_state(qdot, acceleration, jnp.zeros_like(aux)), model.pack_state(
        shared.instantiate(dqdot, qdot), acceleration_direction, jnp.zeros_like(aux)
    )


def prepare_inertia_solver(model, q):
    """Prepare reusable spatial inertia solves.

    Args:
        model: PCS model.
        q: Configuration vector.

    Returns:
        Callable solving vector or matrix force inputs on the executing device.
    """
    return solver(
        model, *prepare(model, q, jnp.zeros(model.num_velocities, dtype=q.dtype))
    )
