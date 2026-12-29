# ruff: noqa: UP018
"""Evaluate strain at material frames."""

from typing import Any

import warp as wp

from ...status import StatusCode

_INVALID_INPUT = wp.constant(int(StatusCode.INVALID_INPUT))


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
        basis: Six strain components per sample in the local link frame.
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
