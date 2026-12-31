"""Evaluate one world per CPU work item."""

from typing import Any

import warp as wp

from ..equations import constraint_rate


@wp.kernel(enable_backward=False)
def evaluate_world_rates_cpu_kernel(
    first_world: int,
    jacobian: wp.array3d[wp.float64],
    v: wp.array2d[Any],
    rate: wp.array2d[wp.float64],
) -> None:
    """Apply all rows in one CPU worker range.

    Args:
        first_world: First world assigned to the worker.
        jacobian: Tangent rows.
        v: Generalized velocities.
        rate: Output gap rates.

    Returns:
        None. Add mechanical motion to each rate.
    """
    world = first_world + wp.tid()
    for i in range(jacobian.shape[1]):
        rate[world, i] = constraint_rate(world, i, jacobian, v)
