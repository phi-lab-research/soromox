"""Angular and linear components of JAX spatial vectors and matrices."""

from jax import Array


def angular_part(x: Array) -> Array:
    """Extract angular components.

    Args:
        x: Spatial vector or matrix with six rows, angular components first.

    Returns:
        The first three rows, preserving any columns.
    """
    return x[:3]


def linear_part(x: Array) -> Array:
    """Extract linear components.

    Args:
        x: Spatial vector or matrix with six rows, angular components first.

    Returns:
        The last three rows, preserving any columns.
    """
    return x[3:]
