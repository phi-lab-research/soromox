"""Positive definite solves and singularity detection."""

import jax
import jax.numpy as jnp
import numpy as np

from soromox.execution.jax.math.linear_algebra import cholesky_solve


def test_cholesky_solve() -> None:
    """Keep the good row valid through a compiled batch with a singular row."""
    matrix = jnp.array([[4.0, 1.0], [1.0, 2.0]])
    rhs = jnp.array([1.0, -2.0])
    solve = jax.jit(jax.vmap(cholesky_solve, in_axes=(0, None)))
    x, failed = solve(jnp.stack((matrix, jnp.zeros_like(matrix))), rhs)
    np.testing.assert_array_equal(failed, [False, True])
    np.testing.assert_allclose(matrix @ x[0], rhs, atol=1e-6)
