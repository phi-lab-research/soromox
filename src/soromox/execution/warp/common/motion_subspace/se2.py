# ruff: noqa: UP018
"""Planar motion and wrench derivatives with fixed twist rates.

The planar tangent J = I + cosc A + tanc A² has just two powers.
Use explicit 3 by 3 matrices for each supplied direction.
"""

import warp as wp

from soromox.execution.warp.common.jacobian_coefficients import (
    planar_coefficients,
    planar_second_derivatives,
    planar_slopes,
)

wp.set_module_options({"enable_backward": False})


@wp.func
def _ad(x: wp.vec3d) -> wp.mat33d:
    """Planar adjoint of an angular-first twist."""
    A = wp.mat33d()
    A[1, 0] = x[2]
    A[1, 2] = -x[0]
    A[2, 0] = -x[1]
    A[2, 1] = x[0]
    return A


@wp.func
def _directional_derivative(
    A: wp.mat33d, D: wp.mat33d, dx: wp.float64, values: wp.vec3d, slopes: wp.vec2d
) -> wp.mat33d:
    """Differentiate J for the changes D in A and dx in the squared angle."""
    return (
        dx * (slopes[0] * A + slopes[1] * (A * A))
        + values[1] * D
        + values[2] * (A * D + D * A)
    )


@wp.func
def integrated_twist_directional_derivatives(
    omega: wp.vec3d, omega_dot: wp.vec3d, omega_ddot: wp.vec3d, direction: wp.vec3d
) -> tuple[wp.vec3d, wp.vec3d, wp.vec3d]:
    """Differentiate J @ omega_dot, J @ omega_ddot and J_dot @ omega_dot.

    The input direction changes only the integrated twist omega. Its
    velocity and acceleration are held fixed, as in the spatial operation.
    """
    z = omega[0]
    cutoff = wp.float64(0.0)
    values = planar_coefficients(z, cutoff)
    slopes = planar_slopes(z, cutoff)
    second = planar_second_derivatives(z, cutoff, values, slopes)
    A = _ad(omega)
    B = _ad(omega_dot)
    D = _ad(direction)
    dx = wp.float64(2.0) * z * direction[0]
    x_dot = wp.float64(2.0) * z * omega_dot[0]
    dx_dot = wp.float64(2.0) * direction[0] * omega_dot[0]
    dT = _directional_derivative(A, D, dx, values, slopes)
    mixed = second * (x_dot * dx) + slopes * dx_dot
    dTd = (
        mixed[0] * A
        + mixed[1] * (A * A)
        + x_dot * (slopes[0] * D + slopes[1] * (D * A + A * D))
        + dx * (slopes[0] * B + slopes[1] * (B * A + A * B))
        + values[2] * (D * B + B * D)
    )
    return dT * omega_dot, dT * omega_ddot, dTd * omega_dot


@wp.func
def wrench_projection_directional_derivative(
    omega: wp.vec3d, wrench: wp.vec3d, direction: wp.vec3d
) -> wp.vec3d:
    """Differentiate J.T @ wrench with the planar wrench held fixed."""
    z = omega[0]
    values = planar_coefficients(z, wp.float64(0.0))
    slopes = planar_slopes(z, wp.float64(0.0))
    dx = wp.float64(2.0) * z * direction[0]
    dT = _directional_derivative(_ad(omega), _ad(direction), dx, values, slopes)
    return wp.transpose(dT) * wrench
