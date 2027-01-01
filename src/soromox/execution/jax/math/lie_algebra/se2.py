"""Planar rigid motions in angular z, linear x and linear y order."""

import jax.numpy as jnp
from jax import Array

from . import so2
from .jacobian_coefficients import planar_coefficients, sine_over_angle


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


def exp_motion(xi: Array, directions: Array, acceleration: Array | None) -> Array:
    """Evaluate a planar increment and its motion at the displaced origin.

    Args:
        xi: Rotation and two linear exponential coordinates.
        directions: Coordinate rates by column, with physical velocity last
            when computing acceleration.
        acceleration: Second time derivative of xi, or None for columns only.

    Returns:
        Pose, one row per direction and optional bias acceleration.
    """
    angle, x, y = xi
    a, b, da, db, dda, ddb = planar_coefficients(angle)
    u, v, w = directions
    dx, dy = da * x - db * y, db * x + da * y
    rates = jnp.stack((u, a * v - b * w + dx * u, b * v + a * w + dy * u), axis=1)
    rows = [jnp.stack((angle, a * x - b * y, b * x + a * y))[None], rates]
    if acceleration is not None:
        alpha, ax, ay = acceleration
        speed = u[-1]
        rows.append(
            jnp.stack(
                (
                    alpha,
                    a * ax
                    - b * ay
                    + alpha * dx
                    + 2 * speed * (da * v[-1] - db * w[-1])
                    + speed**2 * (dda * x - ddb * y),
                    b * ax
                    + a * ay
                    + alpha * dy
                    + 2 * speed * (db * v[-1] + da * w[-1])
                    + speed**2 * (ddb * x + dda * y),
                )
            )[None]
        )
    return jnp.concatenate(rows)


def bracket(left: Array, right: Array) -> Array:
    """Evaluate the planar Lie bracket over trailing direction axes.

    Args:
        left: Angular z and linear xy components on axis one.
        right: Components broadcastable against left.

    Returns:
        Planar commutator with vanishing rotation.
    """
    x = left[:, 2] * right[:, 0] - left[:, 0] * right[:, 2]
    y = left[:, 0] * right[:, 1] - left[:, 1] * right[:, 0]
    return jnp.stack((jnp.zeros_like(x), x, y), axis=1)
