"""Spatial component conventions for Warp."""

import numpy as np
import warp as wp

from soromox.execution.warp.math.spatial import Mat6, angular_part, column, linear_part


@wp.kernel
def _split(matrix: Mat6, out: wp.array[wp.vec3d]) -> None:
    """Read the two halves of a spatial column.

    Args:
        matrix: Six spatial columns.
        out: Two vectors per column.

    Returns:
        None. Write angular and linear components in order.
    """
    i = wp.tid()
    v = column(matrix, i)
    out[2 * i] = angular_part(v)
    out[2 * i + 1] = linear_part(v)


def test_spatial_components(device: str) -> None:
    """Check component and column order for a nonsymmetric matrix.

    Args:
        device: Warp device alias.
    """
    matrix = np.arange(36, dtype=np.float64)
    out = wp.empty(12, dtype=wp.vec3d, device=device)
    wp.launch(_split, dim=6, inputs=[Mat6(*matrix)], outputs=[out], device=device)
    np.testing.assert_array_equal(out.numpy().reshape(6, 6), matrix.reshape(6, 6).T)
