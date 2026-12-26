# ruff: noqa: UP018
"""Small dense solves on the Warp device."""

import warp as wp

from .spatial import Mat6, Vec6d


@wp.func
def cholesky_solve(M: Mat6, b: Vec6d, n: int) -> Vec6d:
    """Factor and solve the active symmetric positive definite block.

    Args:
        M: Padded symmetric matrix.
        b: Padded right hand side.
        n: Active dimension from one to six.

    Returns:
        Padded solution with NaN in the first slot for a nonpositive pivot.
    """
    L = Mat6()
    x = Vec6d()
    for i in range(n):
        t = b[i]
        for j in range(i + 1):
            d = M[i, j]
            for k in range(j):
                d -= L[i, k] * L[j, k]
            if i == j:
                if d <= wp.float64(0.0):
                    x[0] = wp.float64(wp.nan)
                    return x
                L[i, i] = wp.sqrt(d)
            else:
                L[i, j] = d / L[j, j]
                t -= L[i, j] * x[j]
        x[i] = t / L[i, i]
    for ii in range(n):
        i = n - ii - 1
        t = x[i]
        for j in range(i + 1, n):
            t -= L[j, i] * x[j]
        x[i] = t / L[i, i]
    return x
