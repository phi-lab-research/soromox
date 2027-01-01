"""Generalized load solves with shared inertia factors."""

import jax
import jax.numpy as jnp
import numpy as np

from soromox.execution.jax.mechanics.dense import solve_inertia
from soromox.execution.jax.mechanics.inertia_solve import solve_generalized_loads


def test_generalized_loads() -> None:
    """Preserve each world's inertia and return one acceleration column per load."""
    inertia = jnp.array([[1.0, 2.0], [4.0, 8.0]])
    loads = jnp.arange(12.0).reshape(2, 3, 2)
    accelerations = solve_generalized_loads(lambda load: load / inertia, loads)
    np.testing.assert_array_equal(
        inertia[..., None] * accelerations, loads.swapaxes(-2, -1)
    )
    single = solve_generalized_loads(lambda load: load / inertia[0], loads[0])
    np.testing.assert_array_equal(single, accelerations[0])


def test_single_precision_equilibration() -> None:
    """Scale mixed units for every load and reject invalid inertias."""
    matrix = jnp.array([[1e-6, 0.25], [0.25, 1e6]], dtype=jnp.float32)
    loads = jnp.array([[1e-3, 2e-3], [1e3, -1e3]], dtype=jnp.float32)
    diagonals = jnp.array([1e-6, 0, -1, jnp.inf, jnp.nan], dtype=matrix.dtype)
    batch = jax.vmap(lambda value: matrix.at[0, 0].set(value))(diagonals)
    solve = jax.jit(jax.vmap(solve_inertia, in_axes=(0, None)))
    for rhs in (loads, loads[:, 0]):
        result, failed = solve(batch, rhs)
        np.testing.assert_array_equal(failed, [False, True, True, True, True])
        np.testing.assert_allclose(matrix @ result[0], rhs, rtol=2e-6)
