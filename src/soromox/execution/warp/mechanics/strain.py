# ruff: noqa: UP018
"""Strain basis columns on the device."""

from typing import Any

import warp as wp

from ...mechanics import traversal
from ...status import StatusCode
from ..math.spatial import Vec6d

_INVALID_INPUT = wp.constant(int(StatusCode.INVALID_INPUT))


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
    degree = (column_index - int(steps[node, traversal.START])) % (
        1 + int(steps[node, traversal.DEGREE])
    )
    x = wp.float64(2.0) * (
        fraction * steps[node, traversal.CELLS] - steps[node, traversal.CELL]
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


@wp.kernel
def evaluate_strain_kernel(
    reference_strain: wp.array2d[Any],
    q: wp.array2d[Any],
    start: int,
    basis: wp.array3d[wp.float64],
    output: wp.array2d[Any],
    status_codes: wp.array[int],
) -> None:
    """Sample the reference field and strain increment without a dynamics solve.

    Args:
        reference_strain: Shared or per-world intrinsic strain.
        q: Generalized coordinates.
        start: First coefficient of the selected link.
        basis: Six rows per sample in material coordinates.
        output: Flattened strain samples.
        status_codes: Non-finite sample diagnostics.

    Returns:
        None. Writes the strain samples and flags invalid results.
    """
    world, row = wp.tid()
    value = wp.float64(reference_strain[world % reference_strain.shape[0], row % 6])
    for j in range(basis.shape[2]):
        value += basis[world % basis.shape[0], row, j] * wp.float64(q[world, start + j])
    output[world, row] = type(reference_strain[0, 0])(value)
    if not wp.isfinite(output[world, row]):
        wp.atomic_max(status_codes, world, _INVALID_INPUT)
