"""Planar motion subspace operations for fixed integrated twist rates.

The planar adjoint satisfies A³ = -theta² A, so J = I + cosc A + tanc A².
Only two scalar coefficients enter the directional and mixed derivatives.
"""

import jax
import jax.numpy as jnp
from jax import Array

from soromox.utils.lie_algebra import se2 as algebra
from soromox.utils.lie_algebra.jacobian_coefficients import _forward_second_derivatives


def _left_jacobian_directional_derivative(
    adjoint: Array,
    adjoint_sq: Array,
    adjoint_direction: Array,
    angle_sq_direction: Array,
    values: tuple[Array, ...],
    derivatives: tuple[Array, ...],
) -> Array:
    """Differentiate the planar left Jacobian along one twist direction.

    Args:
        adjoint: Planar Lie bracket matrix.
        adjoint_sq: Square of the bracket matrix.
        adjoint_direction: Bracket matrix of the twist direction.
        angle_sq_direction: Directional derivative of the squared angle.
        values: The sinc, cosc and tanc factors.
        derivatives: Their first derivatives in the squared angle.

    Returns:
        A 3 by 3 directional derivative matrix.
    """
    _, c, t = values
    _, dc, dt = derivatives
    return (
        angle_sq_direction * (dc * adjoint + dt * adjoint_sq)
        + c * adjoint_direction
        + t * (adjoint_direction @ adjoint + adjoint @ adjoint_direction)
    )


def integrated_twist_derivative_blocks(
    omega: Array,
    basis: Array,
    omega_dot: Array,
    omega_ddot: Array,
    twist_directions: Array,
    *,
    eps: float | Array,
    pose_eps: float | Array | None = None,
) -> tuple[Array, ...]:
    """Evaluate planar motion derivatives with the basis and twist rates fixed.

    Args:
        omega: Integrated planar twist of shape (3,).
        basis: Fixed coordinate basis of shape (3, n).
        omega_dot: Integrated twist velocity of shape (3,).
        omega_ddot: Integrated twist acceleration of shape (3,).
        twist_directions: Integrated twist directions of shape (3, k). Use the basis for
            all coordinate directions.
        eps: Requested Taylor cutoff in radians, bounded to [2, 3].
        pose_eps: Optional cutoff for the exponential map. Defaults to ``eps``.

    Returns:
        The pose of shape (3, 3), the subspace and its rate of shape (3, n), then the
        directional derivatives of velocity, acceleration without bias and convective
        acceleration, each of shape (3, k).
    """
    theta = omega[0]
    values, slopes = algebra._left_jacobian_coefficients_and_x_derivatives(theta, eps)
    _, c, t = values
    _, dc, dt = slopes
    _, ddc, ddt = _forward_second_derivatives(theta, slopes, eps=eps)
    A = algebra.small_adjoint(omega)
    A2 = A @ A
    B = algebra.small_adjoint(omega_dot)
    x_dot = 2 * theta * omega_dot[0]
    T = jnp.eye(3, dtype=omega.dtype) + c * A + t * A2
    Td = _left_jacobian_directional_derivative(A, A2, B, x_dot, values, slopes)

    def along(direction: Array) -> tuple[Array, Array, Array]:
        """Evaluate one column of each motion derivative.

        Args:
            direction: Planar twist direction of shape (3,).

        Returns:
            Velocity, acceleration without bias and convective derivatives.
        """
        D = algebra.small_adjoint(direction)
        dx = 2 * theta * direction[0]
        dx_dot = 2 * omega_dot[0] * direction[0]
        dT = _left_jacobian_directional_derivative(A, A2, D, dx, values, slopes)
        dTd = (
            (ddc * x_dot * dx + dc * dx_dot) * A
            + (ddt * x_dot * dx + dt * dx_dot) * A2
            + x_dot * (dc * D + dt * (D @ A + A @ D))
            + dx * (dc * B + dt * (B @ A + A @ B))
            + t * (D @ B + B @ D)
        )
        return dT @ omega_dot, dT @ omega_ddot, dTd @ omega_dot

    blocks = jax.vmap(along, in_axes=1, out_axes=1)(twist_directions)
    g = algebra.exp(omega, eps if pose_eps is None else pose_eps)
    return g, T @ basis, Td @ basis, *blocks


def integrated_wrench_projection_jacobian(
    omega: Array,
    basis: Array,
    wrench: Array,
    twist_directions: Array,
    *,
    eps: float | Array,
) -> Array:
    """Differentiate the projected planar wrench with the basis held fixed.

    Args:
        omega: Integrated planar twist of shape (3,).
        basis: Fixed coordinate basis of shape (3, n).
        wrench: Fixed planar wrench of shape (3,) in moment then force order.
        twist_directions: Integrated twist directions of shape (3, k). Use the basis for
            all coordinate directions.
        eps: Requested Taylor cutoff in radians, bounded to [2, 3].

    Returns:
        Directional derivatives of the projected wrench, shape (n, k).
        Each column differentiates ``(J_l(omega) @ basis).T @ wrench``.
    """
    values, slopes = algebra._left_jacobian_coefficients_and_x_derivatives(
        omega[0], eps
    )
    A = algebra.small_adjoint(omega)
    A2 = A @ A

    def along(direction: Array) -> Array:
        """Differentiate one transposed Jacobian action.

        Args:
            direction: Planar twist direction of shape (3,).

        Returns:
            The derivative of the transformed wrench before projection.
        """
        D = algebra.small_adjoint(direction)
        dT = _left_jacobian_directional_derivative(
            A, A2, D, 2 * omega[0] * direction[0], values, slopes
        )
        return dT.T @ wrench

    return basis.T @ jax.vmap(along, in_axes=1, out_axes=1)(twist_directions)
