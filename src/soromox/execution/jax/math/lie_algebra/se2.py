"""Planar transformations in spatial coordinates."""

import jax.numpy as jnp
from jax import Array

from . import so2
from .jacobian_coefficients import sine_over_angle


def pose(angle: Array, x: Array, y: Array) -> Array:
    """Embed a planar displacement.

    Args:
        angle: Orientation in radians.
        x: Translation along the first axis.
        y: Translation along the second axis.

    Returns:
        Homogeneous transform.
    """
    return (
        jnp.eye(4, dtype=angle.dtype)
        .at[:3, :3]
        .set(so2.exp(angle))
        .at[:2, 3]
        .set(jnp.stack([x, y]))
    )


def exp(xi: Array) -> Array:
    """Map planar exponential coordinates to a homogeneous transform.

    Args:
        xi: Rotation in radians and translations in meters in z, x, y order.

    Returns:
        Embedded planar exponential.
    """
    angle, x, y = xi
    a = sine_over_angle(angle)
    b = 0.5 * angle * sine_over_angle(0.5 * angle) ** 2
    return pose(angle, a * x - b * y, b * x + a * y)
