"""Solve for generalized accelerations using factored effective inertia."""

from collections.abc import Callable

import jax
from jax import Array


def solve_generalized_loads(
    solve_load: Callable[[Array], Array], generalized_loads: Array
) -> Array:
    """Apply the same inverse effective inertia to each generalized load.

    Args:
        solve_load: Factored solve for one load, optionally batched over worlds.
        generalized_loads: Load rows with shape (..., num_loads, nv).

    Returns:
        Acceleration columns with shape (..., nv, num_loads). Leading world
        axes pass through to the bound solve.
    """
    return jax.vmap(solve_load, in_axes=-2, out_axes=-1)(generalized_loads)
