"""Transform cross sections with JAX poses."""

import jax.numpy as jnp


def contours(poses, grid, height, width, angle):
    """Apply the cross section angle and material frame.

    Args:
        poses: Sampled material poses.
        grid: Unit contour points.
        height: Local y dimension.
        width: Local z dimension.
        angle: Rotation about material x.

    Returns:
        Array of projected points in world axes.
    """
    y = height[:, None] * grid[:, 0]
    z = width[:, None] * grid[:, 1]
    c, s = jnp.cos(angle[:, None]), jnp.sin(angle[:, None])
    local = jnp.stack((c * y - s * z, s * y + c * z), axis=-1)
    return poses[..., None, :3, 3] + jnp.einsum(
        "w...ij,wkj->w...ki", poses[..., :3, 1:3], local
    )
