"""Analytical inertial-effort derivatives for serial spatial motion nodes."""

import jax
import jax.numpy as jnp
from jax import Array, lax, vmap

from soromox.systems.components.inertia import spatial_mass_action
from soromox.utils._linear_action import linear_action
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


def _quaternion_rotation_jacobian(quaternion):
    """Map a stored quaternion variation to a body angular variation.

    Args:
        quaternion: Nonzero scalar-last quaternion, shape ``(4,)``. Its norm
            is included in the derivative of normalization.

    Returns:
        Body angular-variation map, shape ``(3, 4)``.
    """
    xyz, w = quaternion[:3], quaternion[3]
    return (
        2
        * jnp.concatenate(
            (w * jnp.eye(3, dtype=quaternion.dtype) - so3.skew(xyz), -xyz[:, None]),
            axis=1,
        )
        / jnp.dot(quaternion, quaternion)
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
    rotation = _quaternion_rotation_jacobian(q[:4]) @ dq[:4]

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

    # Gravity shares acceleration transport, so combine them before the scan.
    velocity, acceleration, gravity, dvelocity, dacceleration, dgravity = initial
    initial = (velocity, acceleration - gravity, dvelocity, dacceleration - dgravity)

    def forward(state, inputs):
        velocity, acceleration, dvelocity, dacceleration = state
        operators, qi, vi, ai = inputs
        x, s, sd, r, aq, *_, relative_v, relative_a = operators
        pose_direction = s @ qi
        local_dvelocity = r @ qi + s @ vi
        local_dacceleration = aq @ qi + (sd + r) @ vi + s @ ai
        plus_v = velocity + relative_v
        plus_a = (
            acceleration + relative_a + se3.small_adjoint_action(velocity, relative_v)
        )
        state = (
            x @ plus_v,
            x @ plus_a,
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
        )
        return state, state

    _, states = lax.scan(forward, initial, (local, local_dq, local_dv, local_da))

    def node_force(inertia, state):
        velocity, acceleration, dvelocity, dacceleration = state
        momentum = spatial_mass_action(inertia, velocity)
        force = spatial_mass_action(inertia, acceleration) + se3.coadjoint_action(
            velocity, momentum
        )
        dforce = (
            spatial_mass_action(inertia, dacceleration)
            + se3.coadjoint(velocity) @ spatial_mass_action(inertia, dvelocity)
            + se3.coadjoint_bar(momentum) @ dvelocity
        )
        return force, dforce

    # Node forces and projections are independent across the chain. Only wrench
    # transport needs the serial backward sweep.
    forces, dforces = vmap(node_force)(inertias, states)

    def backward(carry, inputs):
        child, dchild = carry
        x, s, force, dforce, qi = inputs
        total = x.T @ (child + force)
        dtotal = x.T @ (dchild + dforce) + se3.coadjoint_bar(total) @ (s @ qi)
        return (total, dtotal), (total, dtotal)

    (root, droot), (totals, dtotals) = lax.scan(
        backward,
        (
            jnp.zeros(6, dtype=q.dtype),
            jnp.zeros((6, dq.shape[1]), dtype=q.dtype),
        ),
        (local[0], local[1], forces, dforces, local_dq),
        reverse=True,
    )

    def project_direction(operators, total, qi):
        _, _, _, _, _, omega, basis, b1, b2, coefficient, _, _ = operators
        return motion_subspace_wrench_jacobian(
            omega,
            basis,
            total,
            hessian_factors=(coefficient, b1, b2),
            q_directions=qi,
            eps=model.tangent_eps,
        )

    general_projection = getattr(model, "_general_inertial_projection_directions", None)
    projection = (
        vmap(project_direction)(local, totals, local_dq)
        if general_projection is None
        else general_projection(q, qd, local, totals, dq, local_dq)
    )
    base_j = jnp.zeros((6, qd.size), dtype=q.dtype)
    if model.floating_base:
        base_j = base_j.at[:, :6].set(base)
    project = model._project_inertial_wrenches
    value = project(local[1], totals[..., None], root[:, None], base_j, indices)[:, 0]
    effort = project(local[1], dtotals, droot, base_j, indices)
    effort = effort.at[indices].add(projection, mode="drop")
    if model.floating_base:
        # d(B.T @ F) includes rotation of the body wrench into world axes.
        projection = -base.T @ jnp.concatenate(
            (so3.skew(root[:3]) @ rotation, so3.skew(root[3:]) @ rotation)
        )
        effort = effort.at[:6].add(projection)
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
        Inverse adjoint ``(6, 6)``, body pose variation ``(6,)``, motion subspace
        and its direction ``(6, max_dof)``, and local velocity/convective
        acceleration paired with their directions ``(6,)``. The pose variation
        represents transport derivatives through spatial cross products.
    """
    omega_dot = basis @ qd
    omega_dot_direction = basis_direction @ qd + basis @ dqd
    inverse_adjoint, tangent, _, tangent_direction, _, _ = (
        se3._kinematic_operators_with_state_directional_derivatives(
            omega,
            jnp.zeros_like(omega),
            omega_direction,
            jnp.zeros_like(omega),
            model.global_eps,
            model.tangent_eps,
            right=True,
        )
    )
    pose_direction = tangent @ omega_direction
    subspace = tangent @ basis
    subspace_direction = tangent_direction @ basis + tangent @ basis_direction
    # Differentiate the polynomial action on the local twist rate directly.
    # This keeps mixed derivatives as six-vectors throughout the recurrence.
    angle_sq = omega[:3] @ omega[:3]
    coefficients, first, second = se3._left_jacobian_coefficients_with_x_derivatives(
        angle_sq, model.tangent_eps
    )
    angle_rate = 2 * (omega[:3] @ omega_dot[:3])
    angle_direction = 2 * (omega[:3] @ omega_direction[:3])
    angle_rate_direction = 2 * (
        omega_direction[:3] @ omega_dot[:3] + omega[:3] @ omega_dot_direction[:3]
    )
    power = omega_dot
    dpower = omega_dot_direction
    rate_power = basis_dot @ qd
    drate_power = basis_dot_direction @ qd + basis_dot @ dqd
    convective, dconvective = rate_power, drate_power
    for i, (c, cx, cxx) in enumerate(zip(coefficients, first, second, strict=True)):
        drate_power = (
            se3.small_adjoint_action(omega_dot_direction, power)
            + se3.small_adjoint_action(omega_dot, dpower)
            + se3.small_adjoint_action(omega_direction, rate_power)
            + se3.small_adjoint_action(omega, drate_power)
        )
        rate_power = se3.small_adjoint_action(
            omega_dot, power
        ) + se3.small_adjoint_action(omega, rate_power)
        dpower = se3.small_adjoint_action(
            omega_direction, power
        ) + se3.small_adjoint_action(omega, dpower)
        power = se3.small_adjoint_action(omega, power)
        sign = -1 if i % 2 == 0 else 1
        convective = convective + sign * (cx * angle_rate * power + c * rate_power)
        dconvective = dconvective + sign * (
            (cxx * angle_direction * angle_rate + cx * angle_rate_direction) * power
            + cx * angle_rate * dpower
            + cx * angle_direction * rate_power
            + c * drate_power
        )
    return (
        inverse_adjoint,
        pose_direction,
        subspace,
        subspace_direction,
        subspace @ qd,
        subspace_direction @ qd + subspace @ dqd,
        convective,
        dconvective,
    )


def dynamics_pushforward(
    model,
    q: Array,
    qd: Array,
    dq: Array,
    dqd: Array,
    qdd: Array | None = None,
    dqdd: Array | None = None,
    *,
    prepared=None,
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
        prepared: Optional local operators, indices and inertias already evaluated
            for these state directions. Primal dynamics can share these operators.

    Returns:
        Generalized effort columns and their directions. With ``qdd=None``,
        both arrays have shape ``(nv, nv + 2)`` and concatenate inertia,
        convective effort, and gravity. With ``qdd`` supplied, both have
        shape ``(nv, 1)`` and contain total inertial effort.
    """
    local, indices, inertias = (
        model._recursive_state_pushforward_nodes(q, qd, dq, dqd)
        if prepared is None
        else prepared
    )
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
    # Total effort transports gravity with acceleration; separate term queries
    # retain the gravity column for callers that need it independently.
    if qdd is not None:
        bias = bias - gravity
        dbias = dbias - dgravity
        gravity = jnp.zeros_like(gravity)
        dgravity = jnp.zeros_like(dgravity)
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
        operators, ids = inputs
        x, pose_direction, s, ds, local_v, dlocal_v, local_c, dlocal_c = operators
        parent_v = x @ velocity
        dparent_v = -se3.small_adjoint_action(pose_direction, parent_v) + x @ dvelocity
        next_v = parent_v + local_v
        next_dv = dparent_v + dlocal_v
        next_bias = (
            x @ bias
            + local_c
            + se3.small_adjoint_action(parent_v, local_v)
            + s @ acceleration[ids]
        )
        next_dbias = (
            -se3.small_adjoint_action(pose_direction, x @ bias)
            + x @ dbias
            + dlocal_c
            + se3.small_adjoint_action(dparent_v, local_v)
            + se3.small_adjoint_action(parent_v, dlocal_v)
            + ds @ acceleration[ids]
            + s @ acceleration_direction[ids]
        )
        next_g = x @ gravity if qdd is None else gravity
        next_dg = (
            -se3.small_adjoint_action(pose_direction, next_g) + x @ dgravity
            if qdd is None
            else dgravity
        )
        if qdd is None:
            next_j = (x @ j).at[:, ids].add(s, mode="drop")
            next_dj = (
                (-se3.small_adjoint(pose_direction) @ (x @ j) + x @ dj)
                .at[:, ids]
                .add(ds, mode="drop")
            )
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
        return state, state

    _, states = lax.scan(forward, initial, (local, indices))

    def node_force(inertia, state):
        next_j, next_v, next_bias, next_g, next_dj, next_dv, next_dbias, next_dg = state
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
        return own, down

    own, down = vmap(node_force)(inertias, states)

    def backward(carry, inputs):
        child, dchild = carry
        x, pose_direction, wrench, dwrench = inputs
        total, dtotal = child + wrench, dchild + dwrench
        return (x.T @ total, x.T @ (se3.coadjoint(pose_direction) @ total + dtotal)), (
            total,
            dtotal,
        )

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
    """Compute inertial effort and a direction using shared scalar/column dispatch.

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
        Individual products use the scalar recurrence; batched directions and
        cotangents share local derivative blocks. Neither path forms inertia.
    """
    value = dynamics_pushforward(
        model, q, qd, jnp.zeros_like(q), jnp.zeros_like(qd), qdd
    )[0][:, 0]
    direction = linear_action(
        _scalar_inertial_action,
        _column_inertial_action,
        (model, q, qd, qdd),
        (dq[:, None], dqd[:, None], dqdd[:, None]),
        qd.size,
        scalar_transpose=_scalar_inertial_pullback,
    )[:, 0]
    return value, direction


def _scalar_inertial_action(residuals, dq, dqd, dqdd=None):
    """Return the inertial-effort direction for a model/state residual tuple.

    Args:
        residuals: Model, configuration, velocity, and acceleration.
        dq: Configuration direction, shape ``(nq,)``.
        dqd: Velocity direction, shape ``(nv,)``.
        dqdd: Optional acceleration direction, shape ``(nv,)``.

    Returns:
        Effort direction, shape ``(nv,)``.
    """
    model, q, qd, qdd = residuals
    return dynamics_pushforward(model, q, qd, dq, dqd, qdd, dqdd)[1][:, 0]


def _column_inertial_action(residuals, dq, dqd, dqdd=None):
    """Return inertial-effort columns sharing local derivative preparation.

    Args:
        residuals: Model, configuration, velocity, and acceleration.
        dq: Configuration directions, shape ``(nq, k)``.
        dqd: Velocity directions, shape ``(nv, k)``.
        dqdd: Optional acceleration directions, shape ``(nv, k)``.

    Returns:
        Effort directions, shape ``(nv, k)``.
    """
    model, q, qd, qdd = residuals
    return inertial_force_with_directions(model, q, qd, qdd, dq, dqd, dqdd)[1]


def inertial_state_directions(model, q, qd, qdd, dq, dqd):
    """Apply inertia derivatives with scalar or batched direction assembly.

    Args:
        model: Host providing analytical motion and inertia nodes.
        q: Configuration, shape ``(nq,)``.
        qd: Generalized velocity, shape ``(nv,)``.
        qdd: Fixed acceleration, shape ``(nv,)``.
        dq: Configuration directions, shape ``(nq, k)``.
        dqd: Velocity directions, shape ``(nv, k)``.

    Returns:
        Inertial-effort directions, shape ``(nv, k)``. One direction uses
        the scalar recurrence; JAX batches and explicit columns share local
        derivative blocks. Transposed actions follow the same batching policy.
    """
    return linear_action(
        _scalar_inertial_action,
        _column_inertial_action,
        (model, q, qd, qdd),
        (dq, dqd),
        qd.size,
        scalar_transpose=_scalar_inertial_state_pullback,
    )


def _scalar_inertial_state_pullback(residuals, cotangent):
    """Pull back inertial effort with acceleration held fixed.

    Args:
        residuals: Model, configuration, velocity, and fixed acceleration.
        cotangent: Generalized-effort cotangent, shape ``(nv,)``.

    Returns:
        Configuration and velocity cotangents, shapes ``(nq,)`` and ``(nv,)``.
    """
    return inertial_force_pullback(*residuals, cotangent)[:2]


def _scalar_inertial_pullback(residuals, cotangent):
    """Apply the shared reverse recurrence at a model/state residual point.

    Args:
        residuals: Model, configuration, velocity, and acceleration.
        cotangent: Generalized-effort cotangent, shape ``(nv,)``.

    Returns:
        Configuration, velocity, and acceleration cotangents.
    """
    return inertial_force_pullback(*residuals, cotangent)


def inertial_force_pullback(model, q, qd, qdd, cotangent):
    """Pull back inertial effort through motion and virtual-work recurrences.

    Virtual velocities satisfy ``w_i = X_i @ w_parent + S_i @ cotangent_i``.
    Consequently, ``cotangent @ effort = sum(w_i @ force_i)``. One reverse
    motion sweep differentiates this scalar pairing. Local motion pullbacks
    transpose the analytical direction formulas; no complete dynamics Jacobian
    or mass matrix is assembled.

    Args:
        model: Host supplying local motion operators and wrench projection.
        q: Configuration, shape ``(nq,)``.
        qd: Generalized velocity, shape ``(nv,)``.
        qdd: Generalized acceleration, shape ``(nv,)``.
        cotangent: Generalized-effort cotangent, shape ``(nv,)``.

    Returns:
        Configuration, velocity, and acceleration cotangents with shapes
        ``(nq,)``, ``(nv,)``, and ``(nv,)``.
    """
    zero_q, zero_qd = jnp.zeros_like(q), jnp.zeros_like(qd)
    local, indices, inertias = model._recursive_state_pushforward_nodes(
        q, qd, zero_q, zero_qd
    )
    x, _, s, _, local_v, _, local_c, _ = local
    local_a = jnp.pad(qdd, (0, 1))[indices]
    local_w = jnp.pad(cotangent, (0, 1))[indices]
    root_motion, base, _ = root_state(
        model, q, qd, qdd, zero_q[:, None], zero_qd[:, None]
    )
    root_v, root_a, root_g = root_motion[:3]
    root_w = base @ cotangent[:6] if model.floating_base else jnp.zeros_like(root_v)

    def forward(state, inputs):
        velocity, acceleration, virtual = state
        transform, subspace, relative_v, relative_c, a, w = inputs
        parent_v = transform @ velocity
        parent_a = transform @ acceleration
        parent_w = transform @ virtual
        state = (
            parent_v + relative_v,
            parent_a
            + relative_c
            + se3.small_adjoint_action(parent_v, relative_v)
            + subspace @ a,
            parent_w + subspace @ w,
        )
        return state, (*state, parent_v, parent_a, parent_w)

    _, states = lax.scan(
        forward,
        (root_v, root_a - root_g, root_w),
        (x, s, local_v, local_c, local_a, local_w),
    )
    dual_inertias = (
        inertias
        if inertias.shape[-1] == 6
        else jnp.swapaxes(inertias.reshape(-1, 6, 6), -1, -2).reshape(-1, 36)
    )

    def node_pullback(inertia, dual_inertia, velocity, acceleration, virtual):
        momentum = spatial_mass_action(inertia, velocity)
        force = spatial_mass_action(inertia, acceleration) + se3.coadjoint_action(
            velocity, momentum
        )
        velocity_bar = se3.coadjoint_bar(momentum).T @ virtual - spatial_mass_action(
            dual_inertia, se3.small_adjoint_action(velocity, virtual)
        )
        return velocity_bar, spatial_mass_action(dual_inertia, virtual), force

    own = vmap(node_pullback)(inertias, dual_inertias, *states[:3])

    def reverse(carry, inputs):
        child_v, child_a, child_w = carry
        transform, relative_v, a, w, parent_v, parent_a, parent_w, fv, fa, fw = inputs
        velocity_bar, acceleration_bar, virtual_bar = (
            child_v + fv,
            child_a + fa,
            child_w + fw,
        )
        parent_velocity_bar = velocity_bar + se3.coadjoint_action(
            relative_v, acceleration_bar
        )
        relative_velocity_bar = velocity_bar - se3.coadjoint_action(
            parent_v, acceleration_bar
        )
        pose_bar = -(
            se3.coadjoint_action(parent_v, parent_velocity_bar)
            + se3.coadjoint_action(parent_a, acceleration_bar)
            + se3.coadjoint_action(parent_w, virtual_bar)
        )
        subspace_bar = jnp.outer(acceleration_bar, a) + jnp.outer(virtual_bar, w)
        parent = (
            transform.T @ parent_velocity_bar,
            transform.T @ acceleration_bar,
            transform.T @ virtual_bar,
        )
        return parent, (pose_bar, subspace_bar, relative_velocity_bar, acceleration_bar)

    root_bars, local_bars = lax.scan(
        reverse,
        (jnp.zeros(6, dtype=q.dtype),) * 3,
        (x, local_v, local_a, local_w, *states[3:], *own),
        reverse=True,
    )

    def local_directions(dq, dqd):
        operators = model._recursive_state_pushforward_nodes(q, qd, dq, dqd)[0]
        return operators[1], operators[3], operators[5], operators[7]

    q_bar, qd_bar = jax.linear_transpose(local_directions, zero_q, zero_qd)(local_bars)
    base_j = jnp.zeros((6, qd.size), dtype=q.dtype)
    if model.floating_base:
        base_j = base_j.at[:, :6].set(base)
    qdd_bar = model._project_inertial_wrenches(
        s, local_bars[3][..., None], root_bars[1][:, None], base_j, indices
    )[:, 0]
    if model.floating_base:
        velocity_bar, acceleration_bar, virtual_bar = root_bars
        velocity_bar = velocity_bar + jnp.concatenate(
            (
                jnp.cross(acceleration_bar[3:], root_v[3:]),
                jnp.cross(root_v[:3], acceleration_bar[3:]),
            )
        )
        proper_a = base @ qdd[:6] - root_g
        rotation_bar = -(
            jnp.cross(root_v[:3], velocity_bar[:3])
            + jnp.cross(root_v[3:], velocity_bar[3:])
            + jnp.cross(proper_a[:3], acceleration_bar[:3])
            + jnp.cross(proper_a[3:], acceleration_bar[3:])
            + jnp.cross(root_w[:3], virtual_bar[:3])
            + jnp.cross(root_w[3:], virtual_bar[3:])
        )
        q_bar = q_bar.at[:4].add(_quaternion_rotation_jacobian(q[:4]).T @ rotation_bar)
        qd_bar = qd_bar.at[:6].add(base.T @ velocity_bar)
    return q_bar, qd_bar, qdd_bar
