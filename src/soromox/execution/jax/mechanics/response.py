"""Apply a mechanical factorization to independent loads."""

from collections.abc import Callable

import jax
from jax import Array


def solve_columns(solve: Callable[[Array], Array], loads: Array) -> Array:
    """Map a retained linear solve over load rows in one world.

    Args:
        solve: Linear response to one force, with factors bound outside the map.
        loads: Forces in (num_loads, num_dofs) order.

    Returns:
        Acceleration columns in (num_dofs, num_loads) order.
    """
    return jax.vmap(solve, out_axes=1)(loads)
