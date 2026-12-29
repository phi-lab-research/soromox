"""Transform cross sections with native Warp poses."""

from functools import lru_cache
from math import prod
from typing import Any

import warp as wp

from ...mechanics.cross_sections import CrossSectionContours, reference_grid
from ...runtime import ModelRuntime
from ..operands import array


@wp.kernel
def _cross_section_contours_kernel(
    poses: wp.array4d[Any],
    reference_contour: wp.array2d[Any],
    height: wp.array[Any],
    width: wp.array[Any],
    angle: wp.array[Any],
    vertices: wp.array4d[Any],
) -> None:
    """Write one contour point in world coordinates per thread.

    Launch (worlds, samples, points) threads on the pose stream. Each
    thread writes its own xyz triple. Singleton dimensions and angles
    broadcast over worlds. Keep all input buffers alive through the launch.

    Args:
        poses: Material to world transforms ending in (4, 4).
        reference_contour: Dimensionless (points, 2) contour in local yz coordinates.
        height: Local y scale in meters, shared or per world.
        width: Local z scale in meters, shared or per world.
        angle: Rotation about material x in radians, shared or per world.
        vertices: Caller storage for world positions in meters.

    Returns:
        None. Fill vertices without modifying the input poses or reference contour.
    """
    w, i, j = wp.tid()
    y = reference_contour[j, 0] * height[w % height.shape[0]]
    z = reference_contour[j, 1] * width[w % width.shape[0]]
    a = angle[w % angle.shape[0]]
    c = wp.cos(a)
    s = wp.sin(a)
    local_y = c * y - s * z
    local_z = s * y + c * z
    # Warp unrolls the three coordinate stores at compile time.
    for k in range(3):
        vertices[w, i, j, k] = (
            poses[w, i, k, 3]
            + poses[w, i, k, 1] * local_y
            + poses[w, i, k, 2] * local_z
        )


def resolve(runtime: ModelRuntime, name: str) -> CrossSectionContours:
    """Bind contour projection and retain two reference contours per runtime.

    Args:
        runtime: Owner of the world groups and device buffers.
        name: Operation identifier.

    Returns:
        A query that reuses contour storage when dimensions or poses change.
    """

    @lru_cache(maxsize=2)
    def device_contour(rectangular: bool, points: int) -> wp.array:
        """Upload the dimensionless contour shared by all matching groups.

        Args:
            rectangular: Select a square or circular reference contour.
            points: Number of vertices in each contour.

        Returns:
            Device coordinates with shape (points, 2).
        """
        return array(runtime, reference_grid(rectangular, points))

    def cross_section_contours(
        poses: wp.array,
        height: wp.array,
        width: wp.array,
        angle: wp.array,
        *,
        rectangular: bool,
        points: int,
    ) -> wp.array:
        """Transform all vertices in one launch for the model group.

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
        shape = poses.shape[:-2]
        flat = (shape[0], prod(shape[1:]))
        result = wp.empty((*flat, points, 3), dtype=poses.dtype, device=poses.device)
        wp.launch(
            _cross_section_contours_kernel,
            (*flat, points),
            inputs=[
                poses.reshape((*flat, 4, 4)),
                device_contour(rectangular, points),
                height,
                width,
                angle,
                result,
            ],
            device=poses.device,
        )
        return result.reshape((*shape, points, 3))

    return CrossSectionContours(runtime, name, cross_section_contours)
