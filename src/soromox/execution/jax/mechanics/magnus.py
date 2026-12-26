"""Spatial increments for a right multiplied body strain."""

import jax.numpy as jnp
from jax import Array


def increment(length: Array, left: Array, right: Array) -> Array:
    """Apply the fourth order two point Magnus rule.

    Args:
        length: Physical step lengths in meters.
        left: First Gauss strain per interval.
        right: Second Gauss strain per interval.

    Returns:
        Exponential coordinates of each relative pose.
    """
    a, b = left[:, :3], right[:, :3]
    bracket = jnp.concatenate(
        (jnp.cross(a, b), jnp.cross(a, right[:, 3:]) + jnp.cross(left[:, 3:], b)),
        axis=1,
    )
    h = length[:, None]
    return h * (left + right) / 2 + (3**0.5 / 12) * h * h * bracket
