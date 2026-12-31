"""Rotations in the xy plane."""

import jax.numpy as jnp
from jax import Array


def exp(angle: Array) -> Array:
    """Map a heading to a planar rotation.

    Args:
        angle: Heading in radians.

    Returns:
        2 by 2 rotation.
    """
    c, s = jnp.cos(angle), jnp.sin(angle)
    return jnp.array([[c, -s], [s, c]], dtype=angle.dtype)
