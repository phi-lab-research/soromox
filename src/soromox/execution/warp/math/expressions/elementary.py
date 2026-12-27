"""Elementary functions for numeric and symbolic Warp inputs."""

import numpy as np

from .graph import COS, POSITIVE, ROOT, SIN, STEP, Scalar, ScalarExpression


def positive(x: Scalar) -> Scalar:
    """Evaluate the positive part.

    Args:
        x: A number or a scalar expression.

    Returns:
        Numeric result or a node of the same graph.
    """
    return (
        x.graph.node(POSITIVE, x.index)
        if isinstance(x, ScalarExpression)
        else max(x, 0.0)
    )


def sin(x: Scalar) -> Scalar:
    """Evaluate the sine in radians.

    Args:
        x: A number or a scalar expression.

    Returns:
        Numeric result or a node of the same graph.
    """
    return x.graph.node(SIN, x.index) if isinstance(x, ScalarExpression) else np.sin(x)


def cos(x: Scalar) -> Scalar:
    """Evaluate the cosine in radians.

    Args:
        x: A number or a scalar expression.

    Returns:
        Numeric result or a node of the same graph.
    """
    return x.graph.node(COS, x.index) if isinstance(x, ScalarExpression) else np.cos(x)


def sqrt(x: Scalar) -> Scalar:
    """Evaluate the square root.

    Args:
        x: A number or a scalar expression.

    Returns:
        Numeric result or a node of the same graph.
    """
    return (
        x.graph.node(ROOT, x.index) if isinstance(x, ScalarExpression) else np.sqrt(x)
    )


def step(x: Scalar) -> Scalar:
    """Evaluate the unit step with value zero at zero.

    Args:
        x: A number or a scalar expression.

    Returns:
        Numeric result or a node of the same graph.
    """
    if isinstance(x, ScalarExpression):
        return x.graph.node(STEP, x.index)
    return float(x > 0.0)
