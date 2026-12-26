# ruff: noqa: UP018
"""Strain basis columns on the device."""

import warp as wp

from ...mechanics import serial as s
from ..math.spatial import Vec6d


@wp.func
def basis_column(
    steps: wp.array2d[wp.float64],
    components: wp.array[int],
    node: int,
    column_index: int,
    fraction: wp.float64,
) -> Vec6d:
    """Evaluate a Legendre column in the owning cell.

    Args:
        steps: Increment descriptors.
        components: Spatial index for each coefficient.
        node: Current increment.
        column_index: Generalized velocity index.
        fraction: Reference link fraction.

    Returns:
        Spatial derivative of strain with respect to this coordinate.
    """
    degree = (column_index - int(steps[node, s.START])) % (
        1 + int(steps[node, s.DEGREE])
    )
    x = wp.float64(2.0) * (
        fraction * steps[node, s.CELLS] - steps[node, s.CELL]
    ) - wp.float64(1.0)
    previous = wp.float64(0.0)
    value = wp.float64(1.0)
    for k in range(1, degree + 1):
        next_value = (
            wp.float64(2 * k - 1) * x * value - wp.float64(k - 1) * previous
        ) / wp.float64(k)
        previous = value
        value = next_value
    out = Vec6d()
    out[components[column_index]] = value
    return out
