"""Planar rigid motions in angular z, linear x and linear y order."""

import jax.numpy as jnp
from jax import Array

from . import so2
from .jacobian_coefficients import sine_over_angle


def exp(xi: Array) -> Array:
    """Compute the SE(2) exponential.

    Args:
        xi: Rotation and two linear exponential coordinates.

    Returns:
        3 by 3 homogeneous planar transform.
    """
    pose = exp_pose(xi)
    rotation = so2.exp(pose[0])
    return jnp.eye(3, dtype=xi.dtype).at[:2, :2].set(rotation).at[:2, 2].set(pose[1:])


def exp_pose(xi: Array) -> Array:
    """Map planar exponential coordinates to a compact pose.

    Args:
        xi: Rotation and two linear exponential coordinates.

    Returns:
        Angle in radians followed by x and y displacement in meters.
    """
    angle, x, y = xi
    a = sine_over_angle(angle)
    b = 0.5 * angle * sine_over_angle(0.5 * angle) ** 2
    return jnp.stack((angle, a * x - b * y, b * x + a * y))


def compose_pose(parent: Array, local: Array) -> Array:
    """Compose two planar increments in angle and translation coordinates.

    Args:
        parent: Parent pose in the reference frame.
        local: Child pose in the parent frame.

    Returns:
        Child angle and translation in the reference frame.
    """
    angle, x, y = parent
    delta, u, v = local
    c, s = jnp.cos(angle), jnp.sin(angle)
    return jnp.stack((angle + delta, x + c * u - s * v, y + s * u + c * v))
