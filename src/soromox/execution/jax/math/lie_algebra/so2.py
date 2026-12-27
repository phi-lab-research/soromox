"""Planar rotations embedded in spatial axes."""

import jax.numpy as jnp
from jax import Array


def exp(angle: Array) -> Array:
    """Rotate about local z.

    Args:
        angle: Heading in radians.

    Returns:
        Embedded 3 by 3 rotation.
    """
    c, s = jnp.cos(angle), jnp.sin(angle)
    return jnp.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=angle.dtype)
