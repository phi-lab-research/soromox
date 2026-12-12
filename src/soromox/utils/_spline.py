"""Fixed polynomial bases for cubic interpolation on uniform grids."""

import numpy as np


def uniform_cubic_basis(size: int) -> tuple[np.ndarray, np.ndarray]:
    """Express not-a-knot cubic B-spline weights in each unit grid interval.

    Args:
        size: Number of sample nodes on [-1,1], at least four.

    Returns:
        Starting coefficient index per interval and polynomial coefficients of
        shape (size-1,4,4), ordered by increasing power then basis index.

    Raises:
        ValueError: If fewer than four sample nodes are supplied.
    """
    if size < 4:
        raise ValueError("Cubic interpolation requires at least four nodes")
    # Work in grid-index coordinates, where each interval has unit length.
    knots = np.r_[np.zeros(4), np.arange(2, size - 2), np.full(4, size - 1)]
    starts = np.clip(np.arange(size - 1) + 2, 3, size - 1) - 3
    coefficients = np.zeros((size - 1, 4, 4))
    for cell, start in enumerate(starts):
        span = start + 3
        basis = [np.array([1.0]), np.zeros(1), np.zeros(1), np.zeros(1)]
        for degree in range(1, 4):
            saved = np.zeros(degree + 1)
            for r in range(degree):
                left = np.array([cell - knots[span + 1 - degree + r], 1.0])
                right = np.array([knots[span + r + 1] - cell, -1.0])
                term = basis[r] / (left[0] + right[0])
                basis[r] = saved + np.convolve(right, term)
                saved = np.convolve(left, term)
            basis[degree] = saved
        coefficients[cell] = np.stack(basis, axis=1)
    return starts.astype(np.int32), coefficients
