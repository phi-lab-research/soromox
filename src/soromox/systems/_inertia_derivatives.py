"""Analytical inertial-effort derivatives for serial spatial motion nodes."""

import jax.numpy as jnp
from jax import lax, vmap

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
    local, indices, inertias = model._inertial_derivative_nodes(q, qd, a)
    # Internal coordinates have one extra leading quaternion entry relative to qd.
    q_indices = indices + model.num_base_coordinates - model.num_base_velocities
    local_dq = jnp.pad(dq, ((0, 1), (0, 0)))[q_indices]
    local_dv = jnp.pad(dqd, ((0, 1), (0, 0)))[indices]
    initial, base, rotation = root_state(model, q, qd, a, dq, dqd)

    def forward(state, inputs):
        velocity, acceleration, gravity, dvelocity, dacceleration, dgravity = state
        operators, qi, vi = inputs
        x, s, sd, r, aq, *_, relative_v, relative_a = operators
        pose_direction = s @ qi
        local_dvelocity = r @ qi + s @ vi
        local_dacceleration = aq @ qi + (sd + r) @ vi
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

    _, states = lax.scan(forward, initial, (local, local_dq, local_dv))

    def backward(carry, inputs):
        child, dchild, effort = carry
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
        effort = effort.at[ids].add(s.T @ dtotal + projection, mode="drop")
        return (total, dtotal, effort), None

    (root, droot, effort), _ = lax.scan(
        backward,
        (
            jnp.zeros(6, dtype=q.dtype),
            jnp.zeros((6, dq.shape[1]), dtype=q.dtype),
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
        effort = effort.at[:6].add(base.T @ droot + projection)
    return effort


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
        model: Host providing serial motion nodes and primal dynamics terms.
        q: Configuration, shape ``(nq,)``.
        qd: Generalized velocity, shape ``(nv,)``.
        dq: Configuration direction, shape ``(nq,)``.
        dqd: Velocity direction, shape ``(nv,)``.

    Returns:
        ``M, Cqd, G, dM, dCqd, dG``; matrices have shape ``(nv, nv)`` and
        effort vectors have shape ``(nv,)``.
    """
    zero = jnp.zeros_like(qd)

    def direction(velocity, acceleration, velocity_direction):
        return inertial_force_directions(
            model, q, velocity, acceleration, dq[:, None], velocity_direction[:, None]
        )[:, 0]

    dg = direction(zero, zero, zero)
    dc = direction(qd, zero, dqd) - dg
    dm = vmap(lambda a: direction(zero, a, zero) - dg, out_axes=1)(
        jnp.eye(qd.size, dtype=q.dtype)
    )
    return (*model._assemble_dynamics_terms(q, qd), dm, dc, dg)
