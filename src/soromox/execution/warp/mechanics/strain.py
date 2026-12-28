# ruff: noqa: UP018
"""Strain basis columns on the device."""

from typing import Any

import warp as wp

from ...mechanics import traversal
from ...status import StatusCode
from ..math.spatial import Vec6d

_INVALID_INPUT = wp.constant(int(StatusCode.INVALID_INPUT))


@wp.struct
class BasisTable:
    """Native strain data shared by motion and material projection.

    Attributes:
        components: Spatial component of each generalized strain coordinate.
        samples: Custom mode values by shared or local world, column and site.
        legendre_coefficients: Optional transforms for the polynomial fast path.
    """

    components: wp.array[int]
    samples: wp.array3d[wp.float64]
    legendre_coefficients: wp.array2d[wp.float64]


@wp.func
def basis_column(
    steps: wp.array2d[wp.float64],
    basis: BasisTable,
    world: int,
    length: wp.float64,
    node: int,
    column_index: int,
    fraction: wp.float64,
    slot: int,
) -> Vec6d:
    """Read a sampled column or evaluate a built-in polynomial.

    Args:
        steps: Increment descriptors.
        basis: Native strain tables.
        world: Local world row.
        length: Current reference link length.
        node: Current increment.
        column_index: Generalized velocity index.
        fraction: Reference link fraction.
        slot: Left or right integration sample, or the material endpoint.

    Returns:
        Spatial derivative of strain with respect to this coordinate.
    """
    components = basis.components
    start = int(steps[node, traversal.SAMPLE_START])
    value = wp.float64(1.0)
    if start >= 0:
        column = start + column_index - int(steps[node, traversal.START])
        value = basis.samples[world % basis.samples.shape[0], column, slot]
    else:
        modes = basis.legendre_coefficients
        degree = (column_index - int(steps[node, traversal.START])) % (
            1 + int(steps[node, traversal.DEGREE])
        )
        x = wp.float64(2.0) * (
            fraction * steps[node, traversal.CELLS] - steps[node, traversal.CELL]
        ) - wp.float64(1.0)
        previous = wp.float64(0.0)
        limit = degree
        base = int(steps[node, traversal.MODES])
        transformed = wp.float64(0.0)
        if base >= 0:
            limit = int(steps[node, traversal.DEGREE])
            base += column_index - int(steps[node, traversal.START])
            transformed = modes[base, 0]
        for k in range(1, limit + 1):
            next_value = (
                wp.float64(2 * k - 1) * x * value - wp.float64(k - 1) * previous
            ) / wp.float64(k)
            previous = value
            value = next_value
            if base >= 0:
                transformed += modes[base, k] * value
        if base >= 0:
            value = transformed
    if components[column_index] < 3 and steps[node, traversal.NORMALIZE] != wp.float64(
        0.0
    ):
        value = value / length
    out = Vec6d()
    out[components[column_index]] = value
    return out


@wp.kernel
def evaluate_strain_kernel(
    basis: wp.array3d[wp.float64],
    q_start: int,
    normalize_rotation: bool,
    length: wp.array[Any],
    reference_strain: wp.array2d[Any],
    q: wp.array2d[Any],
    output: wp.array2d[Any],
    status_codes: wp.array[int],
) -> None:
    """Sample the reference field and strain increment without a dynamics solve.

    Launch one thread per local world and flattened strain component.
    Each thread writes one output and atomically flags nonfinite values.

    Args:
        basis: Six rows per sample in material coordinates.
        q_start: First coefficient of the selected link.
        normalize_rotation: Scale angular modes by inverse length.
        length: Reference length per shared or local row.
        reference_strain: Shared or per-world intrinsic strain.
        q: Generalized coordinates.
        output: Flattened strain samples.
        status_codes: Non-finite sample diagnostics.

    Returns:
        None. Writes the strain samples and flags invalid results.
    """
    world, row = wp.tid()
    value = wp.float64(reference_strain[world % reference_strain.shape[0], row % 6])
    scale = wp.float64(1.0)
    if normalize_rotation and row % 6 < 3:
        scale = scale / wp.float64(length[world % length.shape[0]])
    for j in range(basis.shape[2]):
        value += (
            scale
            * basis[world % basis.shape[0], row, j]
            * wp.float64(q[world, q_start + j])
        )
    output[world, row] = type(reference_strain[0, 0])(value)
    if not wp.isfinite(output[world, row]):
        wp.atomic_max(status_codes, world, _INVALID_INPUT)
