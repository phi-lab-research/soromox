"""Differentiable FP64 complex arithmetic for native Warp kernels.

Complex values use wp.vec2d(real, imaginary). These primitives preserve Warp
reverse-mode differentiation, including integer powers with a custom adjoint.
"""

import warp as wp

__all__ = [
    "complex_multiply",
    "complex_divide",
    "complex_power",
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


@wp.func
def complex_power(z: wp.vec2d, n: int) -> wp.vec2d:
    """Raise a complex value to a nonnegative integer power.

    Args:
        z: Complex base as (real, imaginary).
        n: Nonnegative integer exponent.

    Returns:
        The complex power as a two-component FP64 vector.
    """
    value = wp.vec2d(wp.float64(1.0), wp.float64(0.0))
    base = z
    exponent = n
    while exponent > 0:
        if exponent % 2 == 1:
            value = complex_multiply(value, base)
        exponent = exponent // 2
        if exponent > 0:
            base = complex_multiply(base, base)
    return value


@wp.func_grad(complex_power)
def _complex_power_grad(z: wp.vec2d, n: int, adj_value: wp.vec2d):
    """Accumulate the reverse derivative of an integer complex power.

    Args:
        z: Complex base used in the forward evaluation.
        n: Nonnegative integer exponent, treated as static.
        adj_value: Incoming real/imaginary adjoint of the complex result.

    Returns:
        None. Accumulates the input derivative into wp.adjoint[z].
    """
    if n > 0:
        d = wp.float64(n) * complex_power(z, n - 1)
        wp.adjoint[z] += wp.vec2d(
            wp.dot(adj_value, d), -adj_value[0] * d[1] + adj_value[1] * d[0]
        )
