"""Transform cross sections with JAX poses."""

from functools import partial

import jax.numpy as jnp
from jax import Array, jit

from ...mechanics.cross_sections import CrossSectionContours, reference_grid
from ...runtime import ModelRuntime


@partial(jit, static_argnames=("rectangular", "points"))
def cross_section_contours(
    poses: Array,
    height: Array,
    width: Array,
    angle: Array,
    *,
    rectangular: bool,
    points: int,
) -> Array:
    """Apply the cross section angle and material frame.

    Args:
        poses: Material to world transforms ending in (4, 4).
        height: Local y scale in meters, shared or per world.
        width: Local z scale in meters, shared or per world.
        angle: Rotation about material x in radians, shared or per world.
        rectangular: Select a square or circular reference contour.
        points: Number of vertices in each contour.

    Returns:
        World positions in meters shaped (worlds, *samples, points, 3).
    """
    # The grid becomes a constant during tracing. Dimensions remain dynamic.
    material_coordinates = jnp.asarray(
        reference_grid(rectangular, points), dtype=poses.dtype
    )
    y = height[:, None] * material_coordinates[:, 0]
    z = width[:, None] * material_coordinates[:, 1]
    c, s = jnp.cos(angle[:, None]), jnp.sin(angle[:, None])
    local = jnp.stack((c * y - s * z, s * y + c * z), axis=-1)
    return poses[..., None, :3, 3] + jnp.einsum(
        "w...ij,wkj->w...ki", poses[..., :3, 1:3], local
    )


def resolve(runtime: ModelRuntime, name: str) -> CrossSectionContours:
    """Bind contour projection to the selected JAX runtime.

    Args:
        runtime: Owner of the homogeneous worlds.
        name: Operation identifier.

    Returns:
        A query that samples the target poses and projects the contour.
    """
    return CrossSectionContours(runtime, name, cross_section_contours)
