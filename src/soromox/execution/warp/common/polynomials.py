"""Fixed scalar polynomials for Warp kernels."""

import warp as wp


def horner(coefficients: tuple[float, ...]) -> wp.Function:
    """Build a float64 evaluator from coefficients in ascending degree order.

    Convert the constants on the host. Quotients of untyped literals inside
    a Warp function would otherwise be evaluated in single precision.
    """
    degree = len(coefficients) - 1
    vector = wp.types.vector(length=len(coefficients), dtype=wp.float64)
    row = wp.constant(vector(*coefficients))

    @wp.func
    def evaluate(x: wp.float64) -> wp.float64:
        value = row[degree]
        for i in range(degree):
            value = value * x + row[degree - i - 1]
        return value

    return evaluate
