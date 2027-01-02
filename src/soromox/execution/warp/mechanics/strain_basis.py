# ruff: noqa: UP018
"""Strain basis columns on the device."""

import warp as wp

from ...mechanics import traversal
from ..math.spatial import Vec6d


@wp.struct
class StrainBasisTable:
    """Native strain data shared by motion and material projection.

    Attributes:
        components: Spatial component of each generalized strain coordinate.
        coefficients: Rows combining elementary modes in ascending Legendre order.
        samples: Custom mode values by shared or local world, column and site.
        component_slots: Slot per node and component, or -1 for reference strain.
        contractions: Left, right, rate and endpoint values by active slot.
    """

    components: wp.array[int]
    coefficients: wp.array2d[wp.float64]
    samples: wp.array3d[wp.float64]
    component_slots: wp.array2d[int]
    contractions: wp.array3d[wp.float64]


@wp.func
def strain_basis_value(
    steps: wp.array2d[wp.float64],
    strain_basis: StrainBasisTable,
    world: int,
    length: wp.float64,
    node: int,
    column_index: int,
    fraction: wp.float64,
    slot: int,
) -> wp.float64:
    """Read a sampled column or evaluate a built-in polynomial.

    Args:
        steps: Increment descriptors.
        strain_basis: Native strain tables.
        world: Local world row.
        length: Current reference link length.
        node: Current increment.
        column_index: Generalized velocity index.
        fraction: Reference link fraction.
        slot: Left or right integration sample, or the material endpoint.

    Returns:
        Value of the single active component of the column.
    """
    components = strain_basis.components
    start = int(steps[node, traversal.SAMPLE_START])
    value = wp.float64(1.0)
    if start >= 0:
        column = start + column_index - int(steps[node, traversal.START])
        value = strain_basis.samples[
            world % strain_basis.samples.shape[0], column, slot
        ]
    else:
        modes = strain_basis.coefficients
        degree = (column_index - int(steps[node, traversal.START])) % (
            1 + int(steps[node, traversal.DEGREE])
        )
        x = wp.float64(2.0) * (
            fraction * steps[node, traversal.CELLS] - steps[node, traversal.CELL]
        ) - wp.float64(1.0)
        previous = wp.float64(0.0)
        limit = degree
        base = int(steps[node, traversal.COEFFICIENT_START])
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
    return value


@wp.func
def strain_basis_column(
    steps: wp.array2d[wp.float64],
    strain_basis: StrainBasisTable,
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
        strain_basis: Native strain tables.
        world: Local world row.
        length: Current reference link length.
        node: Current increment.
        column_index: Generalized velocity index.
        fraction: Reference link fraction.
        slot: Left or right integration sample, or the material endpoint.

    Returns:
        Spatial derivative of strain with respect to this coordinate.
    """
    value = strain_basis_value(
        steps, strain_basis, world, length, node, column_index, fraction, slot
    )
    out = Vec6d()
    out[strain_basis.components[column_index]] = value
    return out
