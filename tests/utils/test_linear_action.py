"""Transformation and dispatch checks for batched linear derivative actions."""

import jax
import jax.numpy as jnp
import pytest
from numpy.testing import assert_allclose

from soromox.utils._linear_action import linear_action

jax.config.update("jax_enable_x64", True)


def _functions(allowed=None, use_pullback=False):
    a = jnp.sin(jnp.arange(12.0).reshape(4, 3) + 0.2)
    b = jnp.cos(jnp.arange(8.0).reshape(4, 2) + 0.3)

    def raw(x, y):
        return jnp.sin(a @ x + b @ y)

    def scalar(residuals, dx, dy):
        assert allowed in (None, "scalar")
        x, y = residuals
        return jnp.cos(a @ x + b @ y) * (a @ dx + b @ dy)

    def columns(residuals, dx, dy):
        assert allowed in (None, "columns")
        x, y = residuals
        return jnp.cos(a @ x + b @ y)[:, None] * (a @ dx + b @ dy)

    def pullback(residuals, cotangent):
        assert allowed in (None, "transpose")
        x, y = residuals
        weighted = jnp.cos(a @ x + b @ y) * cotangent
        return a.T @ weighted, b.T @ weighted

    @jax.custom_jvp
    def custom(x, y):
        return raw(x, y)

    @custom.defjvp
    def rule(primals, tangents):
        return raw(*primals), linear_action(
            scalar,
            columns,
            primals,
            tuple(x[:, None] for x in tangents),
            4,
            scalar_transpose=pullback if use_pullback else None,
        )[:, 0]

    return raw, custom


def _assert_tree(actual, expected):
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        assert_allclose(a, b, rtol=1e-10, atol=1e-11)


@pytest.mark.parametrize("query", ["jvp", "vjp", "jacfwd", "jacrev"])
@pytest.mark.parametrize("use_pullback", [False, True])
def test_scalar_and_matrix_dispatch(query, use_pullback):
    allowed = "scalar" if query in ("jvp", "vjp") else "columns"
    if use_pullback and query == "vjp":
        allowed = "transpose"
    raw, custom = _functions(allowed, use_pullback)
    x, y = jnp.arange(3.0) * 0.1, jnp.arange(2.0) * 0.2

    def transform(f):
        if query == "jvp":
            return lambda x, y: jax.jvp(f, (x, y), (jnp.ones_like(x), jnp.ones_like(y)))
        if query == "vjp":
            return lambda x, y: jax.vjp(f, x, y)[1](jnp.ones(4))
        return getattr(jax, query)(f, argnums=(0, 1))

    _assert_tree(jax.jit(transform(custom))(x, y), transform(raw)(x, y))
    jax.clear_caches()


@pytest.mark.parametrize(
    "query", ["jvp", "vjp", "jacfwd", "jacrev", "hessian", "remat"]
)
@pytest.mark.parametrize("use_pullback", [False, True])
def test_nested_state_batches_and_higher_derivatives(query, use_pullback):
    raw, custom = _functions(use_pullback=use_pullback)
    x = jnp.arange(6.0).reshape(2, 3) * 0.1
    y = jnp.arange(4.0).reshape(2, 2) * 0.2

    def transform(f):
        if query == "jvp":
            return lambda x, y: jax.jvp(f, (x, y), (x + 0.1, y + 0.2))
        if query == "vjp":
            return lambda x, y: jax.vjp(f, x, y)[1](jnp.arange(4.0) * 0.1)
        if query == "hessian":
            return jax.hessian(lambda x, y: jnp.sum(f(x, y)), argnums=(0, 1))
        if query == "remat":
            return jax.grad(
                lambda x, y: jnp.sum(jax.checkpoint(f)(x, y)), argnums=(0, 1)
            )
        return getattr(jax, query)(f, argnums=(0, 1))

    _assert_tree(
        jax.jit(jax.vmap(transform(custom)))(x, y), jax.vmap(transform(raw))(x, y)
    )
    _assert_tree(
        jax.jit(jax.jacfwd(jax.vmap(custom), argnums=(0, 1)))(x, y),
        jax.jacfwd(jax.vmap(raw), argnums=(0, 1))(x, y),
    )
    jax.clear_caches()


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_explicit_columns_and_nonleading_seed_axes(axis):
    a = jnp.arange(12.0).reshape(4, 3) * 0.1
    b = jnp.arange(8.0).reshape(4, 2) * 0.2

    def scalar(residuals, x, y):
        return residuals[0] @ x + residuals[1] @ y

    def columns(residuals, x, y):
        return residuals[0] @ x + residuals[1] @ y

    def action(x, y):
        return linear_action(scalar, columns, (a, b), (x, y), 4)

    x = jnp.arange(30.0).reshape(5, 3, 2) * 0.01
    y = jnp.arange(4.0).reshape(2, 2) * 0.01
    moved = jnp.moveaxis(x, 0, axis)
    actual = jax.jit(jax.vmap(action, in_axes=(axis, None)))(moved, y)
    expected = jax.vmap(lambda x: a @ x + b @ y)(x)
    _assert_tree(actual, expected)

    def transpose(w):
        return jax.linear_transpose(action, jnp.zeros((3, 2)), y)(w)

    w = jnp.arange(40.0).reshape(5, 4, 2) * 0.01
    _assert_tree(
        jax.jit(jax.vmap(transpose))(w),
        (jax.vmap(lambda z: a.T @ z)(w), jax.vmap(lambda z: b.T @ z)(w)),
    )
    jax.clear_caches()


def test_residual_parameter_batches_and_partial_cotangents():
    """Differentiate residual arrays while retaining static and integer leaves."""
    indices = jnp.array([2, 0, 1])

    def scalar(residuals, dx):
        return residuals["scale"] * residuals["matrix"] @ dx[residuals["indices"]]

    def columns(residuals, dx):
        return residuals["scale"] * residuals["matrix"] @ dx[residuals["indices"]]

    def action(matrix, x):
        return linear_action(
            scalar,
            columns,
            {"matrix": matrix, "indices": indices, "scale": 2.0},
            (x[:, None],),
            4,
        )[:, 0]

    def raw(matrix, x):
        return 2.0 * matrix @ x[indices]

    matrix = jnp.arange(24.0).reshape(2, 4, 3) * 0.1
    x = jnp.arange(6.0).reshape(2, 3) * 0.2
    for argnums in (0, 1, (0, 1)):

        def transform(f, argnums=argnums):
            return jax.vmap(
                jax.grad(lambda a, x: jnp.sum(f(a, x) ** 2), argnums=argnums)
            )

        _assert_tree(jax.jit(transform(action))(matrix, x), transform(raw)(matrix, x))
    jax.clear_caches()
