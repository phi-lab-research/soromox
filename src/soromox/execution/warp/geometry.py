"""Transform cross sections with native Warp poses."""

from math import prod
from typing import Any

import warp as wp


@wp.kernel
def _contour_kernel(
    poses: wp.array4d[Any],
    grid: wp.array2d[Any],
    height: wp.array[Any],
    width: wp.array[Any],
    angle: wp.array[Any],
    vertices: wp.array4d[Any],
):
    """Write one world point per thread.

    Args:
        poses: Sampled material poses.
        grid: Unit contour points.
        height: Local y dimension.
        width: Local z dimension.
        angle: Rotation about material x.
        vertices: World positions.
    """
    w, i, j = wp.tid()
    y = grid[j, 0] * height[w % height.shape[0]]
    z = grid[j, 1] * width[w % width.shape[0]]
    a = angle[w % angle.shape[0]]
    c = wp.cos(a)
    s = wp.sin(a)
    for k in range(3):
        vertices[w, i, j, k] = (
            poses[w, i, k, 3]
            + poses[w, i, k, 1] * (c * y - s * z)
            + poses[w, i, k, 2] * (s * y + c * z)
        )


def contours(poses, grid, height, width, angle):
    """Launch the material contour transformation.

    Args:
        poses: Sampled material poses.
        grid: Unit contour points.
        height: Local y dimension.
        width: Local z dimension.
        angle: Rotation about material x.

    Returns:
        Native vertices with trailing shape (points, 3).
    """
    shape = poses.shape[:-2]
    flat = (shape[0], prod(shape[1:]))
    points = grid.shape[0]
    result = wp.empty((*flat, points, 3), dtype=poses.dtype, device=poses.device)
    wp.launch(
        _contour_kernel,
        (*flat, points),
        inputs=[poses.reshape((*flat, 4, 4)), grid, height, width, angle, result],
        device=poses.device,
    )
    return result.reshape((*shape, points, 3))
