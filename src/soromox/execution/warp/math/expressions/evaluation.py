# ruff: noqa: UP018
"""Evaluate scalar instructions on a Warp device."""

from typing import Any

import warp as wp

from . import graph as ops


@wp.func
def eval_operation(op: int, left: Any, right: Any) -> Any:
    """Evaluate one instruction on native scalars or Warp Jets.

    Args:
        op: Arithmetic operation from the expression graph.
        left: First input.
        right: Second input for a binary operation.

    Returns:
        Scalar or Jet with zero slope at a positive part switch.
    """
    if op == ops.ADD:
        return left + right
    if op == ops.MUL:
        return left * right
    if op == ops.INV:
        return wp.float64(1.0) / left
    if op == ops.ROOT:
        return wp.sqrt(left)
    if op == ops.SIN:
        return wp.sin(left)
    if op == ops.COS:
        return wp.cos(left)
    zero = left * wp.float64(0.0)
    if wp.value(left) > wp.float64(0.0):
        if op == ops.POSITIVE:
            return left
        if op == ops.STEP:
            return zero + wp.float64(1.0)
    return zero
