"""Spatial motion subspace operations for fixed integrated twist rates."""

import jax.numpy as jnp
from jax import Array

from soromox.utils.lie_algebra import se3 as algebra


def integrated_twist_derivative_blocks(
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
        algebra._left_jacobian_coefficients_with_x_derivatives(angle_sq, eps)
    )

    ad_omega = algebra.small_adjoint(omega)
    ad_omega_p2 = ad_omega @ ad_omega
    ad_omega_p3 = ad_omega_p2 @ ad_omega
    ad_omega_p4 = ad_omega_p3 @ ad_omega
    ad_omega_p = jnp.stack((ad_omega, ad_omega_p2, ad_omega_p3, ad_omega_p4))

    ad_omega_dot = algebra.small_adjoint(omega_dot)
    ad_omega_p2d = ad_omega_dot @ ad_omega + ad_omega @ ad_omega_dot
    ad_omega_p3d = ad_omega_p2d @ ad_omega + ad_omega_p2 @ ad_omega_dot
    ad_omega_p4d = ad_omega_p3d @ ad_omega + ad_omega_p3 @ ad_omega_dot
    ad_omega_pd = jnp.stack((ad_omega_dot, ad_omega_p2d, ad_omega_p3d, ad_omega_p4d))

    identity = jnp.eye(6, dtype=omega.dtype)
    g = algebra.exp(omega, eps=eps if pose_eps is None else pose_eps)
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
            - algebra.small_adjoint(rate_power) @ Z_derivative
            + ad_omega @ rate_q
        )
        rate_power = ad_omega_dot @ velocity_power + ad_omega @ rate_power
        velocity_q = (
            -algebra.small_adjoint(velocity_power) @ Z_derivative
            + ad_omega @ velocity_q
        )
        acceleration_q = (
            -algebra.small_adjoint(acceleration_power) @ Z_derivative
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


def integrated_wrench_projection_jacobian(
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
        algebra._left_jacobian_coefficients_and_x_derivatives(angle_sq, eps)
    )

    # Differentiate transposed polynomial powers acting on the wrench. The
    # six-column twist derivative is independent of the requested seed count.
    transpose_adjoint = algebra.small_adjoint(omega).T
    power = wrench
    power_derivative = jnp.zeros((6, 6), dtype=omega.dtype)
    derivative = jnp.zeros_like(power_derivative)
    angle_gradient = jnp.concatenate((2 * omega[:3], jnp.zeros(3, dtype=omega.dtype)))
    for c, cx in zip(coefficients, coefficient_x_derivatives, strict=True):
        power_derivative = transpose_adjoint @ power_derivative - algebra.coadjoint_bar(
            power
        )
        power = transpose_adjoint @ power
        derivative = (
            derivative + c * power_derivative + cx * jnp.outer(power, angle_gradient)
        )
    return basis.T @ derivative @ direction_twists
