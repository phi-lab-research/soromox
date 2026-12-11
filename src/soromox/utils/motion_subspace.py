"""Analytical SE(3) motion-subspace derivatives of integrated twist mappings."""

__all__ = [
    "motion_subspace_with_derivatives",
    "motion_subspace_wrench_jacobian",
]

import jax.numpy as jnp
from jax import Array

from soromox.utils.lie_algebra import se3


def motion_subspace_with_derivatives(
    omega: Array,
    basis: Array,
    qd: Array,
    qdd: Array,
    *,
    eps: float | Array,
    tangent_eps: float | Array | None = None,
    basis_dot: Array | None = None,
    basis_acceleration: Array | None = None,
    basis_curvature: Array | None = None,
    q_directions: Array | None = None,
) -> tuple[Array, Array, Array, Array, Array]:
    """Evaluate an SE(3) motion subspace and its configuration derivatives.

    General integrated twists supply the contracted third derivative through
    ``basis_curvature``. All spatial vectors use the proximal frame
    and angular-first ordering. With ``T = J_l(omega)``, the local velocity is
    ``eta = S @ qd`` and acceleration is ``etad = S @ qdd + Sd @ qd``.
    Configuration derivatives hold ``qd`` and ``qdd`` fixed.

    Args:
        omega: Integrated twist, shape ``(6,)``, including any interval scaling.
        basis: Coordinate Jacobian ``d(omega)/dq``, shape ``(6, n)``.
            Includes the same integration scaling as ``omega``.
        qd: Local coordinate velocities, shape ``(n,)``.
        qdd: Local coordinate accelerations, shape ``(n,)``.
        eps: Small-angle threshold for the SE(3) exponential. Also used for
            the dtype-aware tangent-map coefficient series unless overridden.
        tangent_eps: Optional separate threshold for the tangent-map series.
            Defaults to ``eps``; a dtype-aware threshold also applies.
        basis_dot: Contraction ``D(basis)[qd]``, shape ``(6, n)``.
            Omit for a constant basis; otherwise supply this contraction.
        basis_acceleration: Contraction ``D(basis)[qdd]``, shape ``(6, n)``.
            Omit for a constant basis; otherwise supply this contraction.
        basis_curvature: Contraction ``D²(basis)[qd, qd]``, shape ``(6, n)``.
            Required for general twists; zero for affine or quadratic twists.
            Together with ``basis_acceleration`` this is the second time
            derivative of the basis. No dense third derivative is needed.
        q_directions: Optional configuration directions, shape ``(n, k)``.
            Contracts the last two outputs; for a constant basis this happens
            inside the derivative kernel without forming full Jacobians.

    Returns:
        Tuple ``(g, S, Sd, deta_dq, detad_dq)``. ``g = exp(omega)`` has shape
        ``(4, 4)``. ``S = T @ basis`` and its time derivative ``Sd`` have shape
        ``(6, n)``. ``deta_dq`` and ``detad_dq`` are the configuration Jacobians
        of the local velocity and acceleration, each with shape ``(6, n)``,
        or their products with ``q_directions``, each with shape ``(6, k)``.
    """
    tangent_eps = eps if tangent_eps is None else tangent_eps
    if basis_dot is None and basis_acceleration is None and basis_curvature is None:
        g, S, Sd, deta_dq, dS_qdd_dq, dSd_qd_dq = _integrated_twist_derivative_blocks(
            omega,
            basis,
            basis @ qd,
            basis @ qdd,
            tangent_eps,
            q_directions,
            pose_eps=eps,
        )
        detad_dq = dS_qdd_dq + dSd_qd_dq
        return g, S, Sd, deta_dq, detad_dq
    basis_dot = jnp.zeros_like(basis) if basis_dot is None else basis_dot
    basis_acceleration = (
        jnp.zeros_like(basis) if basis_acceleration is None else basis_acceleration
    )
    eye = jnp.eye(6, dtype=omega.dtype)
    omega_dot = basis @ qd
    omega_ddot = basis @ qdd + basis_dot @ qd
    g, T, Td, deta_domega, dT_omega_ddot_domega, dTd_omega_dot_domega = (
        _integrated_twist_derivative_blocks(
            omega,
            eye,
            omega_dot,
            omega_ddot,
            tangent_eps,
            pose_eps=eps,
        )
    )
    S = T @ basis
    Sd = Td @ basis + T @ basis_dot
    deta_dq = deta_domega @ basis + T @ basis_dot
    detad_dq = (
        (dT_omega_ddot_domega + dTd_omega_dot_domega) @ basis
        + (Td + deta_domega) @ basis_dot
        + T @ basis_acceleration
    )
    if basis_curvature is not None:
        detad_dq = detad_dq + T @ basis_curvature
    if q_directions is not None:
        deta_dq = deta_dq @ q_directions
        detad_dq = detad_dq @ q_directions
    return g, S, Sd, deta_dq, detad_dq


def motion_subspace_wrench_jacobian(
    omega: Array,
    basis: Array,
    wrench: Array,
    *,
    eps: float | Array,
    hessian_factors: tuple[float | Array, Array, Array] | None = None,
    q_directions: Array | None = None,
    twist_directions: Array | None = None,
    basis_wrench_directions: Array | None = None,
) -> Array:
    """Differentiate the generalized effort ``S(q).T @ wrench``.

    Here ``S = J_l(omega) @ basis``. The wrench is held fixed in the proximal
    spatial frame. Optional directions are contracted inside the analytical
    expressions without materializing the square configuration Jacobian.

    Args:
        omega: Integrated twist, shape ``(6,)``, including any interval scaling.
        basis: Coordinate Jacobian ``d(omega)/dq``, shape ``(6, n)``.
        wrench: Proximal spatial wrench ``[moment, force]``, shape ``(6,)``.
        eps: Minimum small-angle threshold for dtype-aware SE(3) coefficients.
        hessian_factors: Optional tuple ``(c, B1, B2)`` for an increment whose
            quadratic term is ``c * [xi1(q), xi2(q)]``, where the bracket is
            the se(3) Lie bracket. The twist fields ``xi1`` and ``xi2`` are
            affine in configuration, with coordinate Jacobians ``B1, B2`` of
            shape ``(6, n)``. The scalar ``c`` includes integration scaling.
            These factors supply the changing-basis contribution without forming
            a rank-three Hessian. Omit when ``basis`` is constant.
        q_directions: Optional configuration directions, shape ``(n, k)``.
        twist_directions: Optional precontracted ``basis @ q_directions``,
            shape ``(6, k)``. Mutually exclusive with ``q_directions``.
        basis_wrench_directions: General changing-basis contribution
            ``D(basis)[direction].T @ J_l(omega).T @ wrench``, shape ``(n, k)``.
            Supply this instead of quadratic ``hessian_factors`` for general
            twists. It can be contracted without constructing a Hessian.

    Returns:
        Configuration Jacobian of projected effort, shape ``(n, n)``, or its
        product with ``q_directions``, shape ``(n, k)``. Rows index generalized
        effort; columns index configuration coordinates or directions.
    """
    if twist_directions is not None and q_directions is not None:
        raise ValueError("Supply coordinate directions or twist directions, not both.")
    if twist_directions is not None and hessian_factors is not None:
        raise ValueError("Quadratic factors require coordinate directions.")
    if basis_wrench_directions is not None and hessian_factors is not None:
        raise ValueError("Supply general basis actions or quadratic factors, not both.")
    wrench_jacobian = _integrated_wrench_projection_jacobian(
        omega, basis, wrench, eps, q_directions, twist_directions=twist_directions
    )
    if basis_wrench_directions is not None:
        return wrench_jacobian + basis_wrench_directions
    if hessian_factors is None:
        return wrench_jacobian
    comm_coeff, B_Z1, B_Z2 = hessian_factors
    tangent_wrench = se3.left_jacobian(omega, eps=eps).T @ wrench
    coadjoint_wrench = se3.coadjoint_bar(tangent_wrench)
    B_Z1_directions = B_Z1 if q_directions is None else B_Z1 @ q_directions
    B_Z2_directions = B_Z2 if q_directions is None else B_Z2 @ q_directions
    return wrench_jacobian + comm_coeff * (
        B_Z1.T @ coadjoint_wrench @ B_Z2_directions
        + B_Z2.T @ coadjoint_wrench.T @ B_Z1_directions
    )


def _integrated_twist_derivative_blocks(
    omega, basis, omega_dot, omega_ddot, eps, q_directions=None, *, pose_eps=None
) -> tuple[Array, ...]:
    """Evaluate tangent-map derivative blocks with a fixed coordinate map.

    Args:
        omega: Integrated twist, shape ``(6,)``.
        basis: Fixed coordinate map, shape ``(6, n)``.
        omega_dot: Integrated-twist velocity, shape ``(6,)``.
        omega_ddot: Integrated-twist acceleration, shape ``(6,)``.
        eps: Minimum threshold for dtype-aware tangent-map coefficient series.
        q_directions: Optional coordinate directions, shape ``(n, k)``.
        pose_eps: Optional exponential threshold; defaults to ``eps``.

    Returns:
        Tuple ``(g, S, Sd, velocity_q, acceleration_q, convective_q)``.
        The pose has shape ``(4, 4)`` and ``S, Sd`` have shape ``(6, n)``.
        The last three blocks differentiate ``T @ omega_dot``,
        ``T @ omega_ddot``, and ``Td @ omega_dot`` through ``omega`` while
        holding the twist rates fixed. Their shapes are ``(6, n)`` or
        ``(6, k)`` when contracted with ``q_directions``. The caller adds
        changing-basis contributions for the integrated twist.
    """

    # Coefficient derivatives are with respect to x = ||omega[:3]||**2.
    # Using x avoids divisions by the rotation angle, including at zero.
    angle_sq = jnp.dot(omega[:3], omega[:3])
    angle_sq_rate = 2.0 * jnp.dot(omega[:3], omega_dot[:3])
    coefficients, coefficient_x_derivatives, coefficient_x_second_derivatives = (
        se3._left_jacobian_coefficients_with_x_derivatives(angle_sq, eps)
    )

    ad_omega = se3.small_adjoint(omega)
    ad_omega_p2 = ad_omega @ ad_omega
    ad_omega_p3 = ad_omega_p2 @ ad_omega
    ad_omega_p4 = ad_omega_p3 @ ad_omega
    ad_omega_p = jnp.stack((ad_omega, ad_omega_p2, ad_omega_p3, ad_omega_p4))

    ad_omega_dot = se3.small_adjoint(omega_dot)
    ad_omega_p2d = ad_omega_dot @ ad_omega + ad_omega @ ad_omega_dot
    ad_omega_p3d = ad_omega_p2d @ ad_omega + ad_omega_p2 @ ad_omega_dot
    ad_omega_p4d = ad_omega_p3d @ ad_omega + ad_omega_p3 @ ad_omega_dot
    ad_omega_pd = jnp.stack((ad_omega_dot, ad_omega_p2d, ad_omega_p3d, ad_omega_p4d))

    identity = jnp.eye(6, dtype=omega.dtype)
    g = se3.exp(omega, eps=eps if pose_eps is None else pose_eps)
    T = identity + sum(coefficients[r] * ad_omega_p[r] for r in range(4))
    Td = sum(
        coefficient_x_derivatives[r] * angle_sq_rate * ad_omega_p[r]
        + coefficients[r] * ad_omega_pd[r]
        for r in range(4)
    )
    S = T @ basis
    Sd = Td @ basis
    Z_derivative = basis if q_directions is None else basis @ q_directions
    angle_sq_directions = 2.0 * (omega[:3] @ Z_derivative[:3])
    angle_sq_rate_directions = 2.0 * (omega_dot[:3] @ Z_derivative[:3])

    # Differentiate A**r @ w recursively: D(A @ z) = -ad(z) @ Z + A @ Dz.
    # The mixed block also propagates the time derivative of this recurrence.
    velocity_power, acceleration_power = omega_dot, omega_ddot
    rate_power = jnp.zeros_like(omega_dot)
    velocity_q = jnp.zeros_like(Z_derivative)
    acceleration_q = jnp.zeros_like(Z_derivative)
    rate_q = jnp.zeros_like(Z_derivative)
    deta = jnp.zeros_like(Z_derivative)
    dacceleration = jnp.zeros_like(Z_derivative)
    dconvective = jnp.zeros_like(Z_derivative)
    for r in range(4):
        rate_q = (
            ad_omega_dot @ velocity_q
            - se3.small_adjoint(rate_power) @ Z_derivative
            + ad_omega @ rate_q
        )
        rate_power = ad_omega_dot @ velocity_power + ad_omega @ rate_power
        velocity_q = (
            -se3.small_adjoint(velocity_power) @ Z_derivative + ad_omega @ velocity_q
        )
        acceleration_q = (
            -se3.small_adjoint(acceleration_power) @ Z_derivative
            + ad_omega @ acceleration_q
        )
        velocity_power = ad_omega @ velocity_power
        acceleration_power = ad_omega @ acceleration_power
        c, cx, cxx = (
            coefficients[r],
            coefficient_x_derivatives[r],
            coefficient_x_second_derivatives[r],
        )
        deta = (
            deta + cx * jnp.outer(velocity_power, angle_sq_directions) + c * velocity_q
        )
        dacceleration = (
            dacceleration
            + cx * jnp.outer(acceleration_power, angle_sq_directions)
            + c * acceleration_q
        )
        dconvective = dconvective + (
            jnp.outer(
                cxx * angle_sq_rate * velocity_power + cx * rate_power,
                angle_sq_directions,
            )
            + cx * jnp.outer(velocity_power, angle_sq_rate_directions)
            + cx * angle_sq_rate * velocity_q
            + c * rate_q
        )
    return g, S, Sd, deta, dacceleration, dconvective


def _integrated_wrench_projection_jacobian(
    omega, basis, wrench, eps, q_directions=None, *, twist_directions=None
) -> Array:
    """Contract the tangent-map derivative with a fixed basis and wrench.

    Args:
        twist_directions: Precontracted integrated-twist directions, shape ``(6, k)``.
        omega: Integrated twist, shape ``(6,)``.
        basis: Fixed coordinate map, shape ``(6, n)``.
        wrench: Proximal spatial wrench, shape ``(6,)``.
        eps: Minimum threshold for dtype-aware tangent-map coefficient series.
        q_directions: Optional coordinate directions, shape ``(n, k)``.

    Returns:
        Derivative of ``(J_l(omega) @ basis).T @ wrench`` through ``omega``,
        shape ``(n, n)`` or ``(n, k)`` when directions are supplied.
    """
    direction_twists = (
        (basis if q_directions is None else basis @ q_directions)
        if twist_directions is None
        else twist_directions
    )
    angle_sq = jnp.dot(omega[:3], omega[:3])
    coefficients, coefficient_x_derivatives = (
        se3._left_jacobian_coefficients_and_x_derivatives(angle_sq, eps)
    )

    # Differentiate transposed polynomial powers acting on the wrench. The
    # six-column twist derivative is independent of the requested seed count.
    transpose_adjoint = se3.small_adjoint(omega).T
    power = wrench
    power_derivative = jnp.zeros((6, 6), dtype=omega.dtype)
    derivative = jnp.zeros_like(power_derivative)
    angle_gradient = jnp.concatenate((2 * omega[:3], jnp.zeros(3, dtype=omega.dtype)))
    for c, cx in zip(coefficients, coefficient_x_derivatives, strict=True):
        power_derivative = transpose_adjoint @ power_derivative - se3.coadjoint_bar(
            power
        )
        power = transpose_adjoint @ power
        derivative = (
            derivative + c * power_derivative + cx * jnp.outer(power, angle_gradient)
        )
    return basis.T @ derivative @ direction_twists
