"""Analytical inertial-effort derivatives for serial spatial motion nodes."""

import jax.numpy as jnp
from jax import Array, lax

from soromox.systems.components.inertia import spatial_mass_action
from soromox.utils.lie_algebra import se3, so3
from soromox.utils.motion_subspace import (
    motion_subspace_with_derivatives,
    motion_subspace_wrench_jacobian,
)


def local_operators(
    omega, basis, b1, b2, coefficient, qd, a, *, eps, tangent_eps, quadratic=True
):
    """Prepare local motion and derivative blocks for an integrated twist.

    Args:
        omega: Integrated twist, shape ``(6,)``.
        basis: Twist coordinate Jacobian, shape ``(6, m)``.
        b1: First affine strain basis for the quadratic twist term, shape ``(6, m)``.
        b2: Second affine strain basis, same shape; both are zero for affine twists.
        coefficient: Scalar multiplier of the quadratic Lie bracket.
        qd: Local coordinate velocity, shape ``(m,)``.
        a: Local coordinate acceleration, shape ``(m,)``.
        eps: Exponential small-angle threshold.
        tangent_eps: Tangent-map small-angle threshold.
        quadratic: Whether the integrated twist has a changing coordinate basis.

    Returns:
        Inverse adjoint, motion subspace and rate, velocity/acceleration
        configuration derivatives, twist and basis data for wrench projection,
        and relative velocity/acceleration. Spatial vectors have six entries.
    """

    def basis_rate(rate):
        return coefficient * (
            se3.small_adjoint(b1 @ rate) @ b2 - se3.small_adjoint(b2 @ rate) @ b1
        )

    g, s, sd, r, acceleration_q = motion_subspace_with_derivatives(
        omega,
        basis,
        qd,
        a,
        basis_dot=basis_rate(qd) if quadratic else None,
        basis_acceleration=basis_rate(a) if quadratic else None,
        eps=eps,
        tangent_eps=tangent_eps,
    )
    return (
        se3.adjoint_inverse(g),
        s,
        sd,
        r,
        acceleration_q,
        omega,
        basis,
        b1,
        b2,
        coefficient,
        s @ qd,
        s @ a + sd @ qd,
    )


def root_state(model, q, qd, a, dq, dqd):
    """Initialize body motion and analytical directions at a spatial root.

    Args:
        model: Spatial robot with fixed or quaternion floating base.
        q: Stored configuration, shape ``(nq,)``; quaternions need not be unit length.
        qd: Generalized world-frame base/internal velocity, shape ``(nv,)``.
        a: Fixed generalized acceleration, shape ``(nv,)``.
        dq: Configuration direction columns, shape ``(nq, k)``.
        dqd: Velocity direction columns, shape ``(nv, k)``.

    Returns:
        Root state ``(velocity, acceleration, gravity, dvelocity, dacceleration,
        dgravity)``, base velocity map ``(6, 6)``, and body rotation directions
        ``(3, k)``. Fixed roots return zero motion and rotation directions.
    """
    zero = jnp.zeros(6, dtype=q.dtype)
    directions = jnp.zeros((6, dq.shape[1]), dtype=q.dtype)
    if not model.floating_base:
        return (
            (
                zero,
                zero,
                se3.adjoint_inverse(model.g0) @ model.g,
                directions,
                directions,
                directions,
            ),
            jnp.zeros((6, 6), dtype=q.dtype),
            directions[:3],
        )
    base, bias, velocity, gravity = model._floating_base_body_kinematics(q, qd)
    # Body angular perturbation of the normalized scalar-last quaternion.
    xyz, w = q[:3], q[3]
    rotation_q = 2 * jnp.concatenate(
        (w * jnp.eye(3, dtype=q.dtype) - so3.skew(xyz), -xyz[:, None]), axis=1
    )
    rotation = rotation_q @ dq[:4] / jnp.dot(q[:4], q[:4])

    def rotate_direction(value):
        return jnp.concatenate(
            (so3.skew(value[:3]) @ rotation, so3.skew(value[3:]) @ rotation)
        )

    dvelocity = rotate_direction(velocity) + base @ dqd[:6]
    acceleration = base @ a[:6]
    dacceleration = rotate_direction(acceleration)
    dacceleration = dacceleration.at[3:].add(
        so3.skew(velocity[3:]) @ dvelocity[:3] - so3.skew(velocity[:3]) @ dvelocity[3:]
    )
    return (
        (
            velocity,
            acceleration + bias,
            gravity,
            dvelocity,
            dacceleration,
            rotate_direction(gravity),
        ),
        base,
        rotation,
    )


def inertial_force_directions(model, q, qd, a, dq, dqd):
    """Propagate analytical inertial-effort directions through a serial chain.

    Args:
        model: Host supplying ``_inertial_derivative_nodes(q, qd, a)``.
        q: Configuration, shape ``(nq,)``.
        qd: Generalized velocity, shape ``(nv,)``.
        a: Fixed generalized acceleration, shape ``(nv,)``.
        dq: Configuration directions, shape ``(nq, k)``.
        dqd: Velocity directions, shape ``(nv, k)``.

    Returns:
        Derivatives of ``M @ a + Cqd + G`` along paired state directions,
        shape ``(nv, k)``. All node and root derivatives are analytical.
    """
    return inertial_force_with_directions(model, q, qd, a, dq, dqd)[1]


def inertial_force_with_directions(model, q, qd, a, dq, dqd, da=None):
    """Compute inertial effort and direction columns in one shared recurrence.

    Local derivative blocks are independent of the number of directions, so
    batching a JVP into a complete Jacobian retains efficient column assembly.

    Args:
        model: Host supplying local inertial derivative blocks.
        q: Configuration, shape ``(nq,)``.
        qd: Velocity, shape ``(nv,)``.
        a: Acceleration, shape ``(nv,)``.
        dq: Configuration directions, shape ``(nq, k)``.
        dqd: Velocity directions, shape ``(nv, k)``.
        da: Optional acceleration directions, shape ``(nv, k)``.

    Returns:
        Inertial effort ``(nv,)`` and its direction columns ``(nv, k)``.
    """
    local, indices, inertias = model._inertial_derivative_nodes(q, qd, a)
    # Internal coordinates have one extra leading quaternion entry relative to qd.
    q_indices = indices + model.num_base_coordinates - model.num_base_velocities
    local_dq = jnp.pad(dq, ((0, 1), (0, 0)))[q_indices]
    local_dv = jnp.pad(dqd, ((0, 1), (0, 0)))[indices]
    initial, base, rotation = root_state(model, q, qd, a, dq, dqd)
    local_da = (
        jnp.zeros_like(local_dv)
        if da is None
        else jnp.pad(da, ((0, 1), (0, 0)))[indices]
    )
    if da is not None and model.floating_base:
        initial = (*initial[:4], initial[4] + base @ da[:6], initial[5])

    def forward(state, inputs):
        velocity, acceleration, gravity, dvelocity, dacceleration, dgravity = state
        operators, qi, vi, ai = inputs
        x, s, sd, r, aq, *_, relative_v, relative_a = operators
        pose_direction = s @ qi
        local_dvelocity = r @ qi + s @ vi
        local_dacceleration = aq @ qi + (sd + r) @ vi + s @ ai
        plus_v = velocity + relative_v
        plus_a = acceleration + relative_a + se3.small_adjoint(velocity) @ relative_v
        state = (
            x @ plus_v,
            x @ plus_a,
            x @ gravity,
            x
            @ (
                dvelocity + local_dvelocity + se3.small_adjoint(plus_v) @ pose_direction
            ),
            x
            @ (
                dacceleration
                + local_dacceleration
                - se3.small_adjoint(relative_v) @ dvelocity
                + se3.small_adjoint(velocity) @ local_dvelocity
                + se3.small_adjoint(plus_a) @ pose_direction
            ),
            x @ (dgravity + se3.small_adjoint(gravity) @ pose_direction),
        )
        return state, state

    _, states = lax.scan(forward, initial, (local, local_dq, local_dv, local_da))

    def backward(carry, inputs):
        child, dchild, value, effort = carry
        operators, ids, inertia, state, qi = inputs
        x, s, _, _, _, omega, basis, b1, b2, coefficient, _, _ = operators
        velocity, acceleration, gravity, dvelocity, dacceleration, dgravity = state
        momentum = spatial_mass_action(inertia, velocity)
        force = spatial_mass_action(
            inertia, acceleration - gravity
        ) + se3.coadjoint_action(velocity, momentum)
        dforce = (
            spatial_mass_action(inertia, dacceleration - dgravity)
            + se3.coadjoint(velocity) @ spatial_mass_action(inertia, dvelocity)
            + se3.coadjoint_bar(momentum) @ dvelocity
        )
        total = x.T @ (child + force)
        dtotal = x.T @ (dchild + dforce) + se3.coadjoint_bar(total) @ (s @ qi)
        projection = motion_subspace_wrench_jacobian(
            omega,
            basis,
            total,
            hessian_factors=(coefficient, b1, b2),
            q_directions=qi,
            eps=model.tangent_eps,
        )
        value = value.at[ids].add(s.T @ total, mode="drop")
        effort = effort.at[ids].add(s.T @ dtotal + projection, mode="drop")
        return (total, dtotal, value, effort), None

    (root, droot, value, effort), _ = lax.scan(
        backward,
        (
            jnp.zeros(6, dtype=q.dtype),
            jnp.zeros((6, dq.shape[1]), dtype=q.dtype),
            jnp.zeros_like(qd),
            jnp.zeros((qd.size, dq.shape[1]), dtype=q.dtype),
        ),
        (local, indices, inertias, states, local_dq),
        reverse=True,
    )
    if model.floating_base:
        # d(B.T @ F) includes rotation of the body wrench into world axes.
        projection = -base.T @ jnp.concatenate(
            (so3.skew(root[:3]) @ rotation, so3.skew(root[3:]) @ rotation)
        )
        value = value.at[:6].add(base.T @ root)
        effort = effort.at[:6].add(base.T @ droot + projection)
    return value, effort


def inertial_force_jacobians(model, q, qd, a):
    """Assemble complete inertial-effort state derivative blocks.

    Args:
        model: Host providing serial motion nodes.
        q: Configuration, shape ``(nq,)``.
        qd: Generalized velocity, shape ``(nv,)``.
        a: Fixed acceleration, shape ``(nv,)``.

    Returns:
        Configuration and velocity Jacobians, shapes ``(nv, nq)`` and ``(nv, nv)``.
    """
    seeds = jnp.eye(q.size + qd.size, dtype=q.dtype)
    result = inertial_force_directions(
        model, q, qd, a, seeds[: q.size], seeds[q.size :]
    )
    return result[:, : q.size], result[:, q.size :]


def dynamics_terms_pushforward(model, q, qd, dq, dqd):
    """Differentiate inertia, convective effort and gravity through motion nodes.

    Args:
        model: Host providing local body motion nodes and wrench projection.
        q: Configuration, shape ``(nq,)``.
        qd: Generalized velocity, shape ``(nv,)``.
        dq: Configuration direction, shape ``(nq,)``.
        dqd: Velocity direction, shape ``(nv,)``.

    Returns:
        ``M, Cqd, G, dM, dCqd, dG``; matrices have shape ``(nv, nv)`` and
        effort vectors have shape ``(nv,)``.
    """
    values, directions = dynamics_pushforward(model, q, qd, dq, dqd)
    return (
        values[:, :-2],
        values[:, -2],
        values[:, -1],
        directions[:, :-2],
        directions[:, -2],
        directions[:, -1],
    )


def local_operators_pushforward(
    model,
    omega: Array,
    basis: Array,
    basis_dot: Array,
    omega_direction: Array,
    basis_direction: Array,
    basis_dot_direction: Array,
    qd: Array,
    dqd: Array,
) -> tuple[Array, ...]:
    """Evaluate local motion operators and their state directions.

    Args:
        model: Host supplying exponential and tangent-map thresholds.
        omega: Integrated twist, shape ``(6,)``.
        basis: Twist coordinate Jacobian, shape ``(6, max_dof)``.
        basis_dot: Time derivative of the basis, shape ``(6, max_dof)``.
        omega_direction: Integrated-twist direction, shape ``(6,)``.
        basis_direction: Basis direction, shape ``(6, max_dof)``.
        basis_dot_direction: Direction of the basis time derivative, same shape.
        qd: Local generalized velocity, shape ``(max_dof,)``.
        dqd: Local velocity direction, shape ``(max_dof,)``.

    Returns:
        Eight body-frame arrays pairing the inverse adjoint, motion subspace, local
        twist, and convective acceleration with their directions. Matrix
        shapes are ``(6, 6)`` and ``(6, max_dof)``; vectors have shape ``(6,)``.
    """
    omega_dot = basis @ qd
    omega_dot_direction = basis_direction @ qd + basis @ dqd
    inverse_adjoint, tangent, tangent_dot, tangent_direction, mixed, rate = (
        se3._kinematic_operators_with_state_directional_derivatives(
            omega,
            omega_dot,
            omega_direction,
            omega_dot_direction,
            model.global_eps,
            model.tangent_eps,
            right=True,
        )
    )
    inverse_adjoint_direction = (
        -se3.small_adjoint(tangent @ omega_direction) @ inverse_adjoint
    )
    subspace = tangent @ basis
    subspace_direction = tangent_direction @ basis + tangent @ basis_direction
    subspace_dot = tangent_dot @ basis + tangent @ basis_dot
    subspace_dot_direction = (
        (mixed + rate) @ basis
        + tangent_dot @ basis_direction
        + tangent_direction @ basis_dot
        + tangent @ basis_dot_direction
    )
    return (
        inverse_adjoint,
        inverse_adjoint_direction,
        subspace,
        subspace_direction,
        subspace @ qd,
        subspace_direction @ qd + subspace @ dqd,
        subspace_dot @ qd,
        subspace_dot_direction @ qd + subspace_dot @ dqd,
    )


def dynamics_pushforward(
    model,
    q: Array,
    qd: Array,
    dq: Array,
    dqd: Array,
    qdd: Array | None = None,
    dqdd: Array | None = None,
) -> tuple[Array, Array]:
    """Propagate motion directions forward and wrench directions backward.

    Model parameters are held fixed; root motion is included for floating bases.

    Args:
        model: Host supplying local body motion operators and their directions.
        q: Configuration, shape ``(num_coordinates,)``.
        qd: Generalized velocity, shape ``(num_velocities,)``.
        dq: Configuration direction, shape ``(num_coordinates,)``.
        dqd: Velocity direction, shape ``(num_velocities,)``.
        qdd: Optional acceleration, shape ``(num_velocities,)``.
        dqdd: Its direction, or ``None`` for zero.

    Returns:
        Generalized effort columns and their directions. With ``qdd=None``,
        both arrays have shape ``(nv, nv + 2)`` and concatenate inertia,
        convective effort, and gravity. With ``qdd`` supplied, both have
        shape ``(nv, 1)`` and contain total inertial effort.
    """
    local, indices, inertias = model._recursive_state_pushforward_nodes(q, qd, dq, dqd)
    n = model.num_velocities
    root_motion, base, rotation = root_state(
        model,
        q,
        qd,
        jnp.zeros_like(qd) if qdd is None else qdd,
        dq[:, None],
        dqd[:, None],
    )
    velocity, bias, gravity, dvelocity, dbias, dgravity = root_motion
    dvelocity, dbias, dgravity = dvelocity[:, 0], dbias[:, 0], dgravity[:, 0]
    base_direction = (
        -se3.small_adjoint(
            jnp.concatenate((rotation[:, 0], jnp.zeros(3, dtype=q.dtype)))
        )
        @ base
    )
    base_j = jnp.zeros((6, n), dtype=q.dtype)
    base_dj = jnp.zeros_like(base_j)
    if model.floating_base:
        base_j = base_j.at[:, :6].set(base)
        base_dj = base_dj.at[:, :6].set(base_direction)
        if dqdd is not None:
            dbias = dbias + base @ dqdd[:6]
    initial = (
        base_j if qdd is None else base_j[:, :0],
        velocity,
        bias,
        gravity,
        base_dj if qdd is None else base_dj[:, :0],
        dvelocity,
        dbias,
        dgravity,
    )
    acceleration_direction = jnp.pad(
        jnp.zeros_like(qd) if dqdd is None else dqdd, (0, 1)
    )
    acceleration = (
        jnp.zeros(n + 1, dtype=q.dtype) if qdd is None else jnp.pad(qdd, (0, 1))
    )

    def forward(carry, inputs):
        j, velocity, bias, gravity, dj, dvelocity, dbias, dgravity = carry
        operators, ids, inertia = inputs
        x, dx, s, ds, local_v, dlocal_v, local_c, dlocal_c = operators
        parent_v = x @ velocity
        dparent_v = dx @ velocity + x @ dvelocity
        next_v = parent_v + local_v
        next_dv = dparent_v + dlocal_v
        next_bias = (
            x @ bias
            + local_c
            + se3.small_adjoint_action(parent_v, local_v)
            + s @ acceleration[ids]
        )
        next_dbias = (
            dx @ bias
            + x @ dbias
            + dlocal_c
            + se3.small_adjoint_action(dparent_v, local_v)
            + se3.small_adjoint_action(parent_v, dlocal_v)
            + ds @ acceleration[ids]
            + s @ acceleration_direction[ids]
        )
        next_g = x @ gravity
        next_dg = dx @ gravity + x @ dgravity
        if qdd is None:
            next_j = (x @ j).at[:, ids].add(s, mode="drop")
            next_dj = (dx @ j + x @ dj).at[:, ids].add(ds, mode="drop")
        else:
            next_j, next_dj = j, dj
        state = (
            next_j,
            next_v,
            next_bias,
            next_g,
            next_dj,
            next_dv,
            next_dbias,
            next_dg,
        )
        momentum = spatial_mass_action(inertia, next_v)
        dmomentum = spatial_mass_action(inertia, next_dv)
        force = spatial_mass_action(inertia, next_bias) + se3.coadjoint_action(
            next_v, momentum
        )
        dforce = (
            spatial_mass_action(inertia, next_dbias)
            + se3.coadjoint_action(next_dv, momentum)
            + se3.coadjoint_action(next_v, dmomentum)
        )
        gravity_force = -spatial_mass_action(inertia, next_g)
        dgravity_force = -spatial_mass_action(inertia, next_dg)
        if qdd is None:
            own = jnp.concatenate(
                (
                    spatial_mass_action(inertia, next_j),
                    force[:, None],
                    gravity_force[:, None],
                ),
                axis=1,
            )
            down = jnp.concatenate(
                (
                    spatial_mass_action(inertia, next_dj),
                    dforce[:, None],
                    dgravity_force[:, None],
                ),
                axis=1,
            )
        else:
            own = (force + gravity_force)[:, None]
            down = (dforce + dgravity_force)[:, None]
        return state, (own, down)

    _, (own, down) = lax.scan(forward, initial, (local, indices, inertias))

    def backward(carry, inputs):
        child, dchild = carry
        x, dx, wrench, dwrench = inputs
        total, dtotal = child + wrench, dchild + dwrench
        return (x.T @ total, dx.T @ total + x.T @ dtotal), (total, dtotal)

    (root, droot), (totals, dtotals) = lax.scan(
        backward,
        (jnp.zeros_like(own[0]), jnp.zeros_like(own[0])),
        (local[0], local[1], own, down),
        reverse=True,
    )

    project = model._project_inertial_wrenches
    result = project(local[2], totals, root, base_j, indices)
    direction = project(local[3], totals, root, base_dj, indices) + project(
        local[2], dtotals, droot, base_j, indices
    )
    return result, direction


def inertial_force_pushforward(model, q, qd, qdd, dq, dqd, dqdd):
    """Compute inertial effort and a complete direction without forming inertia.

    Args:
        model: Host supplying local motion operators and analytical derivative nodes.
        q: Configuration, shape ``(nq,)``.
        qd: Velocity, shape ``(nv,)``.
        qdd: Acceleration, shape ``(nv,)``.
        dq: Configuration direction, shape ``(nq,)``.
        dqd: Velocity direction, shape ``(nv,)``.
        dqdd: Acceleration direction, shape ``(nv,)``.

    Returns:
        Inertial effort ``M @ qdd + Cqd + G`` and its direction, both ``(nv,)``.
    """
    if model.floating_base:
        value, directions = inertial_force_with_directions(
            model, q, qd, qdd, dq[:, None], dqd[:, None], dqdd[:, None]
        )
        return value, directions[:, 0]
    value, direction = dynamics_pushforward(model, q, qd, dq, dqd, qdd, dqdd)
    return value[:, 0], direction[:, 0]
