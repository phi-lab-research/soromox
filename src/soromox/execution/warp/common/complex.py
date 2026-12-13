"""Differentiable FP64 complex arithmetic for native Warp kernels.

Complex values use wp.vec2d(real, imaginary).
"""

import warp as wp

__all__ = [
    "complex_multiply",
    "complex_divide",
    "complex_derivative_pullback",
]


@wp.func
def complex_derivative_pullback(derivative: wp.vec2d, adj_value: wp.vec2d) -> wp.vec2d:
    """Apply the real transpose Jacobian of an analytic complex function.

    Args:
        derivative: Complex derivative as (real, imaginary).
        adj_value: Incoming adjoints of the real and imaginary output components.

    Returns:
        Adjoints of the real and imaginary input components.
    """
    return wp.vec2d(
        wp.dot(adj_value, derivative),
        adj_value[1] * derivative[0] - adj_value[0] * derivative[1],
    )


@wp.func
def complex_multiply(a: wp.vec2d, b: wp.vec2d) -> wp.vec2d:
    """Multiply two complex values represented as real/imaginary pairs.

    Args:
        a: First complex value as (real, imaginary).
        b: Second complex value as (real, imaginary).

    Returns:
        The complex product as a two-component FP64 vector.
    """
    return wp.vec2d(a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])


@wp.func
def complex_divide(a: wp.vec2d, b: wp.vec2d) -> wp.vec2d:
    """Divide two complex values represented as real/imaginary pairs.

    Args:
        a: Complex numerator as (real, imaginary).
        b: Nonzero complex denominator as (real, imaginary).

    Returns:
        The complex quotient as a two-component FP64 vector.
    """
    return wp.vec2d(a[0] * b[0] + a[1] * b[1], a[1] * b[0] - a[0] * b[1]) / wp.dot(b, b)
