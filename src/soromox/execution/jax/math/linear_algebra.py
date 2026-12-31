"""Linear solves for JAX arrays."""

from collections.abc import Callable
from contextvars import ContextVar
from typing import TypeVar

import jax
import jax.numpy as jnp
from jax import Array

solve_policy = ContextVar("solve_policy", default="autodiff")


def cholesky_solve(matrix: Array, rhs: Array) -> tuple[Array, Array]:
    """Solve a symmetric positive definite system in one world.

    Args:
        matrix: Square coefficient matrix of shape ``(n, n)``.
        rhs: One load of shape ``(n,)`` or columns of shape ``(n, k)``.

    Returns:
        Solution and a scalar failure flag. A failed factorization substitutes
        the identity before the triangular solves so the caller can mask the row.
    """
    factor = jnp.linalg.cholesky(matrix)
    singular = ~jnp.isfinite(factor).all()
    safe = jnp.where(singular, jnp.eye(matrix.shape[0], dtype=rhs.dtype), factor)
    return jax.scipy.linalg.cho_solve((safe, True), rhs), singular


@jax.custom_jvp
def implicit_solve(matrix: Array, rhs: Array) -> Array:
    """Solve a positive definite system with a matrix action derivative.

    Args:
        matrix: Positive definite inertia of shape (nv, nv) in velocity order.
        rhs: One force or multiple force columns in velocity order.

    Returns:
        Accelerations with the same shape as the loads.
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


_Loads = TypeVar("_Loads")
_Factors = TypeVar("_Factors")


def solve_with_factors(
    factor: Callable[[Array, Array, _Loads], tuple[Array, _Factors]],
    solve: Callable[[_Factors, Array, Array], Array],
    residual: Callable[[Array, Array, _Loads, Array], Array],
    blocks: Array,
    transport: Array,
    loads: _Loads,
) -> Array:
    """Keep the fused primal and apply its factors to residual variations.

    Args:
        factor: Eliminate inertia and loads together, returning solution and factors.
        solve: Apply saved factors and attachment maps to a new force.
        residual: Project inertial effort minus applied load at fixed acceleration.
        blocks: Original local kinetic matrices.
        transport: Motion maps from parent blocks to child boundaries.
        loads: Local efforts including the spatial boundary loads.

    Returns:
        Generalized acceleration. The mixed rule reuses the same factors
        for both directions. Autodiff differentiates explicit elimination.
    """
    if solve_policy.get() != "mixed":
        return factor(blocks, transport, loads)[0]

    @jax.custom_jvp
    def implicit(matrices: Array, maps: Array, forces: _Loads) -> Array:
        """Run the primal elimination for one world.

        Args:
            matrices: Local kinetic blocks.
            maps: Boundary transforms.
            forces: Local net loads.

        Returns:
            Generalized acceleration.
        """
        return factor(matrices, maps, forces)[0]

    @implicit.defjvp
    def differentiate(
        primals: tuple[Array, ...], tangents: tuple[Array, ...]
    ) -> tuple[Array, Array]:
        """Differentiate the force balance with the acceleration held fixed.

        Args:
            primals: Original blocks, maps and loads.
            tangents: Their variations.

        Returns:
            Acceleration and its variation with a symmetric transpose solve.
        """
        matrices, maps, forces = primals
        value, factors = factor(*primals)
        _, change = jax.jvp(lambda *args: residual(*args, value), primals, tangents)
        tangent = jax.lax.custom_linear_solve(
            lambda x: residual(matrices, maps, jax.tree.map(jnp.zeros_like, forces), x),
            -change,
            solve=lambda _, rhs: solve(factors, maps, rhs),
            symmetric=True,
        )
        return value, tangent

    return implicit(blocks, transport, loads)


def small_matrix_product(left: Array, right: Array) -> Array:
    """Contract small spatial matrices in the surrounding elementwise computation.

    Args:
        left: Matrix with shape (..., m, k).
        right: Matrix with shape (..., k, n) and broadcastable leading axes.

    Returns:
        Matrix product with shape (..., m, n).
    """
    return jnp.sum(left[..., None] * right[..., None, :, :], axis=-2)


def least_squares_with_multipliers(matrix: Array, rhs: Array) -> tuple[Array, Array]:
    """Solve a batched least squares problem in the original row units.

    Args:
        matrix: Possibly rank deficient matrices of shape (..., m, n).
        rhs: Right hand sides of shape (..., m).

    Returns:
        Minimum norm solutions x and minimum norm dual vectors y satisfying
        matrix.T @ y = x. Factor the rectangular matrix directly to avoid
        squaring its condition number when determining numerical rank.
    """
    inverse = jnp.linalg.pinv(matrix)
    solution = (inverse @ rhs[..., None])[..., 0]
    return solution, (inverse.swapaxes(-2, -1) @ solution[..., None])[..., 0]


def equilibrate_symmetric(matrix: Array) -> tuple[Array, Array]:
    """Scale the positive diagonal entries of symmetric matrices to one.

    Args:
        matrix: Symmetric matrices of shape (..., n, n).

    Returns:
        Scaled matrices D A D and the diagonal of D. Zero rows keep unit scale.
    """
    diagonal = jnp.diagonal(matrix, axis1=-2, axis2=-1)
    scale = jax.lax.rsqrt(jnp.where(diagonal > 0, diagonal, 1))
    return scale[..., :, None] * matrix * scale[..., None, :], scale


def positive_semidefinite_rank(matrix: Array, tolerance: float) -> Array:
    """Determine the rank of symmetric positive semidefinite matrices.

    Args:
        matrix: Matrices of shape (..., n, n).
        tolerance: Absolute eigenvalue threshold in the supplied units.

    Returns:
        Number of positive eigenvalues above the threshold per matrix.
    """
    return jnp.sum(jnp.linalg.eigvalsh(matrix) > tolerance, axis=-1)
