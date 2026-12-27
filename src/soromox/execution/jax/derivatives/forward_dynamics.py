"""Differentiate the forward dynamics equation at its solved acceleration."""

from collections.abc import Callable

import jax
from jax import Array

from ..math.linear_algebra import solve_policy


def solve_with_factors(
    product: Callable[[Array], Array], solve: Callable[[Array], Array], rhs: Array
) -> Array:
    """Use the symmetric primal factors for both implicit derivative directions.

    Args:
        product: Matrix free inertia action evaluated at the trial state.
        solve: Application of the saved local factors to one load.
        rhs: Applied force minus bias and passive loads.

    Returns:
        Acceleration. Mixed products differentiate the residual with this
        acceleration fixed. Autodiff follows the explicit factorization.
    """
    if solve_policy.get() != "mixed":
        return solve(rhs)
    return jax.lax.custom_linear_solve(
        product, rhs, solve=lambda _, force: solve(force), symmetric=True
    )
