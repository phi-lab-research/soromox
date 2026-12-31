"""Rigid transformations from angular and linear exponential coordinates."""

import jax.numpy as jnp
from jax import Array

from . import so2, so3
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
    omega, linear = xi[:3], xi[3:]
    theta = so3.rotation_angle(omega, eps)
    cosc = one_minus_cosine_over_angle_squared(theta, eps)
    tanc = angle_minus_sine_over_angle_cubed(theta, eps)
    # Apply the left Jacobian directly via the vector triple product.
    translation = (
        (1 - tanc * jnp.sum(omega * omega)) * linear
        + cosc * jnp.cross(omega, linear)
        + tanc * jnp.sum(omega * linear) * omega
    )
    return jnp.block(
        [
            [so3.exp(omega, eps), translation[:, None]],
            [jnp.zeros((1, 3), dtype=xi.dtype), jnp.ones((1, 1), dtype=xi.dtype)],
        ]
    )


def from_planar_pose(pose: Array) -> Array:
    """Embed a planar pose in the spatial xy plane.

    Args:
        pose: Heading in radians and Cartesian x and y displacement in meters.

    Returns:
        4 by 4 homogeneous transform that preserves the z coordinate.
    """
    rotation = so3.from_planar_rotation(so2.exp(pose[0]))
    return jnp.eye(4, dtype=pose.dtype).at[:3, :3].set(rotation).at[:2, 3].set(pose[1:])
