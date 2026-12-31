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
    return pose(*exp_to_pose_coordinates(xi))


def exp_to_pose_coordinates(xi: Array) -> Array:
    """Evaluate the planar exponential without embedding a spatial matrix.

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
