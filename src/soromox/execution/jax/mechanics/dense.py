"""Solve the unconstrained manipulator equation in one JAX world."""

import jax.numpy as jnp
from jax import Array

from ...mechanics import DynamicsTerms
from ..math.linear_algebra import cholesky_solve, implicit_solve, solve_policy


def eval_forward_dynamics(
    terms: DynamicsTerms[Array], tau: Array, solve_additional_loads: Array | None = None
) -> tuple[Array, Array]:
    """Solve for generalized acceleration using a Cholesky factorization.

    Args:
        terms: Inertia and compensation forces in generalized coordinates.
        tau: Applied effort, optionally followed by extra load rows.
        solve_additional_loads: Solve columns after the first when true or None. False returns zeros for those columns.

    Returns:
        Acceleration, optional response columns and a singularity flag.
        The query masks the placeholder solution if factorization fails.
    """
    effort = tau if tau.ndim == 1 else tau[0]
    rhs = effort - terms.coriolis_force - terms.gravity_force - terms.passive_force
    if tau.ndim == 2:
        rhs = jnp.concatenate((rhs[:, None], tau[1:].T), axis=1)
    return solve_inertia(terms.inertia_matrix, rhs, solve_additional_loads)


def solve_inertia(
    matrix: Array, rhs: Array, solve_additional_loads: Array | None = None
) -> tuple[Array, Array]:
    """Factor physical or effective inertia once for all requested loads.

    Args:
        matrix: Symmetric inertia in velocity coordinates.
        rhs: One net effort or a matrix of load columns.
        solve_additional_loads: Solve columns after the first when true or None. False returns zeros for those columns.

    Returns:
        Solution and the singularity flag for this world.
    """
    if solve_policy.get() == "mixed":
        result = implicit_solve(matrix, rhs, solve_additional_loads)
        return result, ~jnp.isfinite(result).all()
    return cholesky_solve(matrix, rhs, solve_additional_loads)
