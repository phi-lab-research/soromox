"""Accuracy and transformation checks for equilibrated inertia solves."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from soromox.execution.jax import _dynamics

jax.config.update("jax_enable_x64", True)


def _problem():
    # A well-scaled reference factor supplies an independent reference even
    # when changing coordinate units makes the physical matrix ill-conditioned.
    lower = np.eye(8) + np.tril(np.full((8, 8), 0.25), -1)
    core = lower @ lower.T
    inverse_lower = np.linalg.solve(lower, np.eye(8))
    inverse = inverse_lower.T @ inverse_lower
    scale = jnp.asarray(2.0 ** np.arange(-12, 12, 3))
    weights = jnp.linspace(-0.4, 0.6, 8)
    rhs = scale * jnp.linspace(0.2, 1.0, 8)

    def matrix(t):
        diagonal = scale * jnp.exp(weights * t)
        return jnp.asarray(core) * diagonal[:, None] * diagonal[None, :]

    def reference(t, b):
        diagonal = scale * jnp.exp(weights * t)
        return (jnp.asarray(inverse) @ (b / diagonal)) / diagonal

    return matrix, reference, rhs


def test_equilibrated_solve_derivatives():
    matrix, reference, rhs = _problem()

    def solve(t, b):
        return _dynamics.solve_equilibrated_inertia(matrix(t), b)

    args = (jnp.asarray(0.3), rhs)
    direction = (jnp.asarray(-0.2), 0.1 * rhs)
    actual = jax.jit(lambda *x: jax.jvp(solve, x, direction))(*args)
    expected = jax.jvp(reference, args, direction)
    for a, b in zip(actual, expected, strict=True):
        assert_allclose(a, b, rtol=2e-12, atol=2e-12)
    for transform in (jax.jacfwd, jax.jacrev):
        actual = jax.jit(transform(solve, argnums=(0, 1)))(*args)
        expected = transform(reference, argnums=(0, 1))(*args)
        for a, b in zip(actual, expected, strict=True):
            assert_allclose(a, b, rtol=2e-12, atol=2e-12)

    def loss(t):
        return jnp.sum(solve(t, rhs) ** 2)

    def reference_loss(t):
        return jnp.sum(reference(t, rhs) ** 2)

    assert_allclose(
        jax.jit(jax.hessian(loss))(args[0]),
        jax.hessian(reference_loss)(args[0]),
        rtol=2e-12,
        atol=2e-12,
    )


@pytest.mark.parametrize("factorized", [False, True])
def test_inertia_solve_matrix_rhs_and_batching(factorized):
    matrix, reference, rhs = _problem()
    t = jnp.asarray(0.3)
    if factorized:

        def solve(b):
            return _dynamics.solve_factored(_dynamics.factor_inertia(matrix(t)), b)
    else:

        def solve(b):
            return _dynamics.solve_equilibrated_inertia(matrix(t), b)

    columns = jnp.stack([rhs, rhs[::-1]], axis=1)
    expected = jax.vmap(lambda b: reference(t, b), in_axes=1, out_axes=1)(columns)
    assert_allclose(jax.jit(solve)(columns), expected, rtol=2e-12, atol=2e-12)
    batched = jax.jit(jax.vmap(solve, in_axes=1, out_axes=1))(columns)
    assert_allclose(batched, expected, rtol=2e-12, atol=2e-12)
