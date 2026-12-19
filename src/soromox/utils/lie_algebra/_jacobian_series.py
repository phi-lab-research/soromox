"""Taylor coefficients shared by the JAX and Warp Jacobian evaluators.

All series use x = theta**2. Generate the tables in Python so neither backend
has to evaluate factorials or round a quotient through float32 in a kernel.
"""

from fractions import Fraction
from math import factorial

# The second spatial derivatives divide cancelling terms by up to theta**9.
# Use the series through two radians. Extra terms cover user cutoffs up to
# three radians. Beyond that the trigonometric forms are well conditioned.
SERIES_ANGLE = 2.0
MAX_SERIES_ANGLE = 3.0
SHORT_ANGLE = 2.0 ** (-52.0 / 14.0)  # float64 machine epsilon to the power 1/14


def _differentiate(row):
    """Differentiate a polynomial stored in increasing order of degree."""
    return tuple(k * value for k, value in enumerate(row) if k)


def _tables(rows):
    """Round once, after taking both derivatives with rational arithmetic."""
    first = tuple(map(_differentiate, rows))
    second = tuple(map(_differentiate, first))
    return tuple(
        tuple(tuple(map(float, row)) for row in block)
        for block in (rows, first, second)
    )


def _generate():
    """Derive the spatial coefficients from the forward scalar functions."""
    forward = tuple(
        tuple(Fraction((-1) ** k, factorial(2 * k + offset)) for k in range(16))
        for offset in (1, 2, 3)
    )
    # For f = cosc or tanc the corresponding spatial pair is f - x f', -f'.
    spatial = tuple(
        tuple((1 - k) * v for k, v in enumerate(row)) for row in forward[1:]
    ) + tuple(tuple(-v for v in _differentiate(row)) for row in forward[1:])
    return _tables(forward), _tables(spatial)


(FORWARD, FORWARD_D1, FORWARD_D2), (SPATIAL, SPATIAL_D1, SPATIAL_D2) = _generate()
