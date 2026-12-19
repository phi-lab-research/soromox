"""Planar motion subspace operations for fixed integrated twist rates.

The planar adjoint satisfies A³ = -theta² A, so J = I + cosc A + tanc A².
Only two scalar coefficients enter the directional and mixed derivatives.
"""

import jax
import jax.numpy as jnp
from jax import Array

from soromox.utils.lie_algebra import se2 as algebra
from soromox.utils.lie_algebra.jacobian_coefficients import _forward_second_derivatives


def _directional_derivative(A, A2, D, dx, values, slopes):
    """Differentiate J along a direction with adjoint D and squared angle change dx."""
    _, c, t = values
    _, dc, dt = slopes
    return dx * (dc * A + dt * A2) + c * D + t * (D @ A + A @ D)


def integrated_twist_derivative_blocks(
    omega, basis, omega_dot, omega_ddot, eps, q_directions=None, *, pose_eps=None
) -> tuple[Array, ...]:
    """Return pose, subspace, subspace rate and three motion derivatives.

    Columns of the last three arrays differentiate J @ omega_dot,
    J @ omega_ddot and J_dot @ omega_dot with the twist rates held fixed.
    """
    theta = omega[0]
    values, slopes = algebra._left_jacobian_coefficients_and_x_derivatives(theta, eps)
    _, c, t = values
    _, dc, dt = slopes
    _, ddc, ddt = _forward_second_derivatives(theta, eps, slopes)
    A = algebra.small_adjoint(omega)
    A2 = A @ A
    B = algebra.small_adjoint(omega_dot)
    x_dot = 2 * theta * omega_dot[0]
    T = jnp.eye(3, dtype=omega.dtype) + c * A + t * A2
    Td = _directional_derivative(A, A2, B, x_dot, values, slopes)

    def along(direction):
        D = algebra.small_adjoint(direction)
        dx = 2 * theta * direction[0]
        dx_dot = 2 * omega_dot[0] * direction[0]
        dT = _directional_derivative(A, A2, D, dx, values, slopes)
        dTd = (
            (ddc * x_dot * dx + dc * dx_dot) * A
            + (ddt * x_dot * dx + dt * dx_dot) * A2
            + x_dot * (dc * D + dt * (D @ A + A @ D))
            + dx * (dc * B + dt * (B @ A + A @ B))
            + t * (D @ B + B @ D)
        )
        return dT @ omega_dot, dT @ omega_ddot, dTd @ omega_dot

    directions = basis if q_directions is None else basis @ q_directions
    blocks = jax.vmap(along, in_axes=1, out_axes=1)(directions)
    g = algebra.exp(omega, eps if pose_eps is None else pose_eps)
    return g, T @ basis, Td @ basis, *blocks


def integrated_wrench_projection_jacobian(
    omega, basis, wrench, eps, q_directions=None, *, twist_directions=None
) -> Array:
    """Differentiate the projected planar wrench with the basis held fixed."""
    directions = twist_directions
    if directions is None:
        directions = basis if q_directions is None else basis @ q_directions
    values, slopes = algebra._left_jacobian_coefficients_and_x_derivatives(
        omega[0], eps
    )
    A = algebra.small_adjoint(omega)
    A2 = A @ A

    def along(direction):
        D = algebra.small_adjoint(direction)
        dT = _directional_derivative(
            A, A2, D, 2 * omega[0] * direction[0], values, slopes
        )
        return dT.T @ wrench

    return basis.T @ jax.vmap(along, in_axes=1, out_axes=1)(directions)
