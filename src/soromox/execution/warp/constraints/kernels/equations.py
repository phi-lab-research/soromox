"""Shared constraint rate evaluation."""

from typing import Any

import warp as wp


@wp.func
def constraint_rate(
    world: int, row: int, jacobian: wp.array3d[wp.float64], v: wp.array2d[Any]
) -> wp.float64:
    """Compute the mechanical contribution to one rate.

    Args:
        world: World index.
        row: Constraint index.
        jacobian: Tangent rows.
        v: Generalized velocities.

    Returns:
        Relative speed along the constraint.
    """
    speed = wp.float64(0.0)
    for j in range(v.shape[1]):
        speed += jacobian[world, row, j] * wp.float64(v[world, j])
    return speed


@wp.kernel(enable_backward=False)
def evaluate_constraint_rates_kernel(
    jacobian: wp.array3d[wp.float64],
    v: wp.array2d[Any],
    rate: wp.array2d[wp.float64],
) -> None:
    """Apply tangent rows to the velocity.

    Args:
        jacobian: Tangent rows.
        v: Velocity.
        rate: Output gap rates.

    Returns:
        None. Write device outputs in place.
    """
    w, i = wp.tid()
    rate[w, i] = constraint_rate(w, i, jacobian, v)
