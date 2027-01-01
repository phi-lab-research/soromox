"""Positive definite solves and singularity detection."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from soromox.execution.jax.math.linear_algebra import (
    cholesky_solve,
    factor_block,
    implicit_solve,
    solve_block,
    solve_block_stages,
)


def test_cholesky_solve() -> None:
    """Keep the good row valid through a compiled batch with a singular row."""
    matrix = jnp.array([[4.0, 1.0], [1.0, 2.0]])
    rhs = jnp.array([1.0, -2.0])
    solve = jax.jit(jax.vmap(cholesky_solve, in_axes=(0, None)))
    x, failed = solve(jnp.stack((matrix, jnp.zeros_like(matrix))), rhs)
    np.testing.assert_array_equal(failed, [False, True])
    np.testing.assert_allclose(matrix @ x[0], rhs, atol=1e-6)
    loads = jnp.stack([rhs, -rhs, rhs * 2], axis=1)
    columns, failed = solve(jnp.stack((matrix, jnp.zeros_like(matrix))), loads)
    np.testing.assert_array_equal(failed, [False, True])
    np.testing.assert_allclose(matrix @ columns[0], loads, atol=1e-6)


@pytest.mark.parametrize("width", [1, 2, 3, 6])
def test_local_factors(width: int) -> None:
    """Solve coupled columns and a fresh vector with the same factor.

    Args:
        width: Static size of the local velocity block.
    """
    rng = np.random.default_rng(56)
    basis = rng.normal(size=(width, width))
    matrix = basis.T @ basis + np.eye(width)
    loads = rng.normal(size=(width, 7))
    factor = jax.jit(factor_block)(jnp.asarray(matrix))
    solve = jax.jit(solve_block)
    forward, actual = jax.jit(solve_block_stages)(factor, jnp.asarray(loads))
    np.testing.assert_allclose(factor @ forward, loads, atol=2e-6)
    np.testing.assert_allclose(forward.T @ forward, loads.T @ actual, atol=3e-6)
    np.testing.assert_allclose(matrix @ np.asarray(actual), loads, atol=2e-6)
    np.testing.assert_allclose(
        solve(factor, jnp.asarray(loads[:, -1])), actual[:, -1], atol=2e-6
    )


@pytest.mark.parametrize("width", [1, 2, 3])
def test_local_pivots(width: int) -> None:
    """Reject nonpositive pivots in one world even with zero applied effort.

    Args:
        width: Number of local coordinates.
    """
    matrix = jnp.eye(width).at[-1, -1].set(0.0)
    batch = jnp.stack((matrix, matrix.at[-1, -1].set(-1.0), jnp.eye(width)))
    factors = jax.jit(jax.vmap(factor_block))(batch)
    values = jax.vmap(solve_block)(factors, jnp.zeros((3, width)))
    np.testing.assert_array_equal(
        jnp.isfinite(values).all(axis=1), [False, False, True]
    )


def test_implicit_solve_pivots() -> None:
    """Apply the same pivot check when differentiating a single precision solve."""
    matrix = jnp.array([[1, 1], [1, 1 + jnp.finfo(jnp.float32).eps]], dtype=jnp.float32)
    rhs = jnp.ones(2, dtype=matrix.dtype)
    solve = jax.jit(implicit_solve)
    assert jnp.isnan(solve(matrix, rhs)).all()
    value, _ = jax.jvp(solve, (matrix, rhs), (jnp.zeros_like(matrix), rhs))
    assert jnp.isnan(value).all()
