# ruff: noqa: UP018
"""Small dense solves on the Warp device."""

import warp as wp

from .spatial import Mat6, Vec6d


@wp.func
def cholesky_solve(matrix: Mat6, rhs: Vec6d, size: int) -> Vec6d:
    """Factor and solve the active symmetric positive definite block.

    Args:
        matrix: Padded symmetric matrix.
        rhs: Padded right hand side.
        size: Active dimension from one to six.

    Returns:
        Padded solution with NaN in the first slot for a nonpositive pivot.
    """
    L = Mat6()
    x = Vec6d()
    for i in range(size):
        t = rhs[i]
        for j in range(i + 1):
            d = matrix[i, j]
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
    for ii in range(size):
        i = size - ii - 1
        t = x[i]
        for j in range(i + 1, size):
            t -= L[j, i] * x[j]
        x[i] = t / L[i, i]
    return x


@wp.func
def factor_ldl_entry(
    system: wp.array3d[wp.float64],
    w: int,
    i: int,
    j: int,
    value: wp.float64,
    regularization: wp.float64,
    tolerance: wp.float64,
) -> int:
    """Accumulate one lower triangle entry of an in-place LDL factorization.

    Args:
        system: Partial factors with diagonal D and strict lower triangle of L.
        w: Batch index.
        i: Current row in increasing order.
        j: Current column in this row, from zero through i.
        value: Original symmetric matrix entry.
        regularization: Diagonal shift.
        tolerance: Relative threshold for skipping a dependent pivot.

    Returns:
        One for an accepted diagonal pivot, zero otherwise.
    """
    zero = wp.float64(0.0)
    independent = int(0)
    initial = value
    for k in range(j):
        value -= system[w, i, k] * system[w, j, k] * system[w, k, k]
    if i == j:
        if regularization > zero or value > tolerance * wp.abs(initial):
            independent = 1
        else:
            value = wp.float64(0.0)
        system[w, i, i] = value + regularization
    else:
        factor = wp.float64(0.0)
        if system[w, j, j] > zero:
            factor = value / system[w, j, j]
        system[w, i, j] = factor
    return independent


@wp.func
def fit_ldl_range(
    w: int,
    system: wp.array3d[wp.float64],
    rhs: wp.array2d[wp.float64],
) -> None:
    """Fit an inconsistent right hand side to the range of an LDL factorization.

    Args:
        w: Local world.
        system: Lower LDL factors with a spare column for diagonal scratch.
        rhs: Input vectors, replaced by reduced right hand sides.

    Returns:
        None. Store the least squares solution for the independent columns
        of L. The upper triangle holds the Cholesky factor of their Gram
        matrix. The subsequent diagonal and transpose solves are unchanged.
    """
    count = rhs.shape[1]
    zero = wp.float64(0.0)
    for i in range(count):
        if system[w, i, i] > zero:
            # Future entries of the right hand side still hold the input values.
            for k in range(i + 1, count):
                rhs[w, i] += system[w, k, i] * rhs[w, k]
            for j in range(i + 1):
                if system[w, j, j] > zero:
                    value = wp.float64(1.0)
                    if j != i:
                        value = system[w, i, j]
                    for k in range(i + 1, count):
                        value += system[w, k, i] * system[w, k, j]
                    for k in range(j):
                        if system[w, k, k] > zero:
                            value -= system[w, k, i] * system[w, k, j]
                    if i == j:
                        system[w, i, count] = wp.sqrt(value)
                        rhs[w, i] /= system[w, i, count]
                    else:
                        system[w, j, i] = value / system[w, j, count]
                        rhs[w, i] -= system[w, j, i] * rhs[w, j]
    for index in range(count):
        i = count - 1 - index
        if system[w, i, i] > zero:
            for j in range(i + 1, count):
                if system[w, j, j] > zero:
                    rhs[w, i] -= system[w, i, j] * rhs[w, j]
            rhs[w, i] /= system[w, i, count]


@wp.func
def solve_ldl(
    w: int,
    system: wp.array3d[wp.float64],
    rhs: wp.array2d[wp.float64],
    least_squares: bool,
) -> None:
    """Apply a positive semidefinite LDL factorization in place.

    Args:
        w: Batch index.
        system: Unit lower factor with D stored on its diagonal. A least
            squares fit needs one additional column for scratch.
        rhs: Right hand sides in batch order.
        least_squares: Fit inconsistent right hand sides to the column space.

    Returns:
        None. Replace the selected vector with a solution, skipping zero pivots.
    """
    count = rhs.shape[1]
    zero = wp.float64(0.0)
    if least_squares:
        fit_ldl_range(w, system, rhs)
    else:
        for i in range(count):
            for j in range(i):
                rhs[w, i] -= system[w, i, j] * rhs[w, j]
    for index in range(count):
        i = count - 1 - index
        value = wp.float64(0.0)
        if system[w, i, i] > zero:
            value = rhs[w, i] / system[w, i, i]
            for j in range(i + 1, count):
                value -= system[w, j, i] * rhs[w, j]
        rhs[w, i] = value
