"""Record strain basis evaluations in Warp derivative expressions."""

import numpy as np

from ....mechanics import traversal
from ...math.expressions.graph import Scalar


def eval_strain_basis(
    motion_traversal: traversal.Traversal,
    row: np.ndarray,
    f: Scalar,
    length: Scalar,
    slot: int = traversal.END,
) -> np.ndarray:
    """Evaluate the strain basis within one backbone cell.

    Args:
        motion_traversal: Tree traversal with one strain component per coordinate.
        row: Cell limits, degree and column range in the traversal.
        f: Dimensionless position along the link, possibly symbolic.
        length: Reference link length in meters.
        slot: Left or right integration sample, or the material endpoint.

    Returns:
        A six-row map from the local cell coordinates to strain increments, angular first.
    """
    start = int(row[traversal.START])
    width = int(row[traversal.STOP]) - start
    basis = np.zeros((6, width), object)
    offset = int(row[traversal.SAMPLE_START])
    if offset >= 0:
        values = motion_traversal.strain_basis.samples[0, offset : offset + width, slot]
    else:
        n = int(row[traversal.DEGREE])
        x = 2 * (f * row[traversal.CELLS] - row[traversal.CELL]) - 1
        polynomials = [1.0, x]
        for k in range(1, n):
            polynomials.append(
                ((2 * k + 1) * x * polynomials[-1] - k * polynomials[-2]) / (k + 1)
            )
        base = int(row[traversal.COEFFICIENT_START])
        if base >= 0:
            values = motion_traversal.strain_basis.coefficients[
                base : base + width, : n + 1
            ] @ np.asarray(polynomials[: n + 1], object)
        else:
            values = [polynomials[j % (n + 1)] for j in range(width)]
    for j in range(width):
        axis = motion_traversal.strain_basis.components[start + j]
        coefficient = values[j]
        basis[axis, j] = (
            coefficient / length
            if axis < 3 and row[traversal.NORMALIZE]
            else coefficient
        )
    return basis
