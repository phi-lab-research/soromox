"""Linear solves for JAX arrays."""

from contextvars import ContextVar

import jax
import jax.numpy as jnp
from jax import Array

solve_policy = ContextVar("solve_policy", default="autodiff")


def cholesky_solve(matrix: Array, rhs: Array) -> tuple[Array, Array]:
    """Solve a symmetric positive definite system in one world.

    Args:
        matrix: Square coefficient matrix of shape ``(n, n)``.
        rhs: Right hand side of shape ``(n,)``.

    Returns:
        Solution and a scalar failure flag. A failed factorization substitutes
        the identity before the triangular solves so the caller can mask the row.
    """
    factor = jnp.linalg.cholesky(matrix)
    singular = ~jnp.isfinite(factor).all()
    safe = jnp.where(singular, jnp.eye(rhs.size, dtype=rhs.dtype), factor)
    return jax.scipy.linalg.cho_solve((safe, True), rhs), singular


@jax.custom_jvp
def implicit_solve(matrix: Array, rhs: Array) -> Array:
    """Solve a positive definite system with a matrix action derivative.

    Args:
        matrix: Positive definite inertia of shape (nv, nv) in velocity order.
        rhs: Net generalized force of shape (nv,).

    Returns:
        Generalized acceleration of shape (nv,).
    """
    return cholesky_solve(matrix, rhs)[0]


@implicit_solve.defjvp
def _solve_jvp(
    primals: tuple[Array, Array], tangents: tuple[Array, Array]
) -> tuple[Array, Array]:
    """Apply the implicit function rule to the linear solve.

    Args:
        primals: Inertia and net force.
        tangents: Their variations.

    Returns:
        Acceleration a and its variation computed by solving M da = dr - dM a.
    """
    matrix, rhs = primals
    dm, dr = tangents
    factor = jnp.linalg.cholesky(matrix)
    a = jax.scipy.linalg.cho_solve((factor, True), rhs)
    return a, jax.scipy.linalg.cho_solve((factor, True), dr - dm @ a)


def factor_block(matrix: Array) -> Array:
    """Factor a positive definite block using its static width.

    Args:
        matrix: Square local inertia with unit diagonal padding.

    Returns:
        Lower Cholesky factor. A failed pivot produces a nonfinite entry.
    """
    if matrix.shape[0] > 2:
        return jnp.linalg.cholesky(matrix)
    first = jnp.sqrt(jnp.where(matrix[0, 0] > 0, matrix[0, 0], jnp.nan))
    if matrix.shape[0] == 1:
        return first.reshape(1, 1)
    lower = (matrix[0, 1] + matrix[1, 0]) * (0.5 / first)
    pivot = matrix[1, 1] - lower * lower
    second = jnp.sqrt(jnp.where(pivot > 0, pivot, jnp.nan))
    return jnp.array([[first, 0.0], [lower, second]], dtype=matrix.dtype)


def solve_block(factor: Array, rhs: Array) -> Array:
    """Apply an existing local Cholesky factor to one or more loads.

    Args:
        factor: Lower triangular factor of a local kinetic block.
        rhs: One vector or a matrix with one load per column.

    Returns:
        Solution with the same shape as the right hand side.
    """
    if factor.shape[0] > 2:
        return jax.scipy.linalg.cho_solve((factor, True), rhs)
    first = rhs[0] / factor[0, 0]
    if factor.shape[0] == 1:
        return (first / factor[0, 0])[None]
    last = (rhs[1] - factor[1, 0] * first) / factor[1, 1]
    second = last / factor[1, 1]
    return jnp.stack(((first - factor[1, 0] * second) / factor[0, 0], second))
