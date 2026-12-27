"""Rigid transformations from angular and linear exponential coordinates."""

import jax.numpy as jnp
from jax import Array

from . import so3
from .jacobian_coefficients import (
    angle_minus_sine_over_angle_cubed,
    one_minus_cosine_over_angle_squared,
)


def exp(xi: Array, eps: float | Array = 1e-10) -> Array:
    """Compute the Lie-group exponential from ``se(3)`` to ``SE(3)``.

    The SO(3) left Jacobian maps the linear coordinates to translation.

    Args:
        xi: Spatial twist with shape ``(6,)`` or ``(6, 1)`` in
            ``[omega_x, omega_y, omega_z, v_x, v_y, v_z]`` order.
        eps: Minimum small-angle series threshold. A dtype-aware threshold may
            select the series over a larger interval to preserve Hessian
            accuracy near zero rotation.

    Returns:
        Homogeneous ``SE(3)`` transform with shape ``(4, 4)``.
    """
    xi = jnp.asarray(xi).reshape(-1)
    theta = so3._rotation_magnitude(xi[:3], eps)
    omega_hat = so3.skew(xi[:3])
    omega_hat_sq = omega_hat @ omega_hat
    cosc = one_minus_cosine_over_angle_squared(theta, eps)
    tanc = angle_minus_sine_over_angle_cubed(theta, eps)
    V = jnp.eye(3, dtype=xi.dtype) + cosc * omega_hat + tanc * omega_hat_sq
    p = V @ xi[3:]
    R = so3._exp_from_skew(omega_hat, theta, eps)

    return jnp.block(
        [
            [R, p.reshape((3, 1))],
            [jnp.zeros((1, 3), dtype=xi.dtype), jnp.ones((1, 1), dtype=xi.dtype)],
        ]
    )
