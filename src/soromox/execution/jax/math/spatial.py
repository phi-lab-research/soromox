"""Angular and linear components of JAX spatial vectors and matrices."""

from jax import Array


def angular_part(spatial_vector: Array) -> Array:
    """Extract angular components.

    Args:
        spatial_vector: Spatial vector or matrix with six rows, angular components first.

    Returns:
        The first three rows, preserving any columns.
    """
    return spatial_vector[:3]


def linear_part(spatial_vector: Array) -> Array:
    """Extract linear components.

    Args:
        spatial_vector: Spatial vector or matrix with six rows, angular components first.

    Returns:
        The last three rows, preserving any columns.
    """
    return spatial_vector[3:]
