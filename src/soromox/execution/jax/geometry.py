"""Transform cross sections with JAX poses."""

import jax.numpy as jnp
from jax import Array


def contours(
    poses: Array, grid: Array, height: Array, width: Array, angle: Array
) -> Array:
    """Apply the cross section angle and material frame.

    Args:
        poses: Material to world transforms ending in (4, 4).
        grid: Dimensionless (points, 2) contour in local yz coordinates.
        height: Local y scale in meters, shared or per world.
        width: Local z scale in meters, shared or per world.
        angle: Rotation about material x in radians, shared or per world.

    Returns:
        World positions in meters shaped (worlds, *samples, points, 3).
    """
    y = height[:, None] * grid[:, 0]
    z = width[:, None] * grid[:, 1]
    c, s = jnp.cos(angle[:, None]), jnp.sin(angle[:, None])
    local = jnp.stack((c * y - s * z, s * y + c * z), axis=-1)
    return poses[..., None, :3, 3] + jnp.einsum(
        "w...ij,wkj->w...ki", poses[..., :3, 1:3], local
    )
