"""Linear algebra on host scalar expressions."""

import numpy as np


def record_linear_solve(matrix: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Record elimination and back substitution on private copies.

    Args:
        matrix: Positive definite inertia of a block or dense system.
        rhs: One force vector or several right hand sides as columns.

    Returns:
        Solutions with the same shape as the right hand sides.
    """
    a, b = matrix.copy(), rhs.copy()
    for i in range(len(b)):
        for j in range(i + 1, len(b)):
            ratio = a[j, i] / a[i, i]
            b[j] -= ratio * b[i]
            a[j, i + 1 :] -= a[i, i + 1 :] * ratio
    for i in reversed(range(len(b))):
        b[i] = (b[i] - a[i, i + 1 :] @ b[i + 1 :]) / a[i, i]
    return b
