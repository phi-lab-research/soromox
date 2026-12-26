"""Warp polynomial evaluation with fixed scalar coefficients."""

import warp as wp


def polynomial_function(coefficients: tuple[float, ...]) -> wp.Function:
    """Build a scalar Warp function that evaluates a polynomial by Horner's rule.

    Args:
        coefficients: Nonempty tuple of scalar coefficients in ascending degree order.

    Returns:
        A differentiable Warp function mapping one float64 value to another.

    Raises:
        ValueError: If the coefficient tuple is empty.
    """
    if not coefficients:
        raise ValueError("A polynomial requires at least one coefficient.")
    degree = len(coefficients) - 1
    vector = wp.types.vector(length=len(coefficients), dtype=wp.float64)
    # Convert on the host to avoid evaluating literal quotients in float32.
    row = wp.constant(vector(*coefficients))

    @wp.func
    def evaluate(x: wp.float64) -> wp.float64:
        """Evaluate the fixed polynomial.

        Args:
            x: Scalar argument.

        Returns:
            Polynomial value at ``x``.
        """
        value = row[degree]
        for i in range(degree):
            value = value * x + row[degree - i - 1]
        return value

    return evaluate
