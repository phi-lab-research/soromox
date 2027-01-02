"""Linear solves for JAX arrays."""

from collections.abc import Callable
from contextvars import ContextVar
from functools import partial
from typing import TypeVar

import jax
import jax.numpy as jnp
from jax import Array

solve_policy = ContextVar("solve_policy", default="autodiff")


def _substitute_columns(
    factor: Array, rhs: Array, solve_additional_loads: Array | None
) -> Array:
    """Apply a Cholesky factor, optionally skipping secondary columns.

    Args:
        factor: Lower Cholesky triangle.
        rhs: Net force followed by optional independent load columns.
        solve_additional_loads: Solve columns after the first when true or None. False returns zeros for those columns.

    Returns:
        Solutions in input order with zeros for skipped columns.
    """
    if solve_additional_loads is None:
        return jax.scipy.linalg.cho_solve((factor, True), rhs)
    primary = jax.scipy.linalg.cho_solve((factor, True), rhs[:, :1])
    secondary = jax.lax.cond(
        solve_additional_loads,
        lambda: jax.scipy.linalg.cho_solve((factor, True), rhs[:, 1:]),
        lambda: jnp.zeros_like(rhs[:, 1:]),
    )
    return jnp.concatenate((primary, secondary), axis=1)


def _checked_cholesky(
    matrix: Array, *, symmetrize_input: bool = True
) -> tuple[Array, Array]:
    """Factor a symmetric matrix and detect unresolved pivots.

    Args:
        matrix: Square coefficient matrix for one world.
        symmetrize_input: Average the input with its transpose before factoring.

    Returns:
        Lower triangle and failure flag. Failed worlds use an identity factor.
    """
    factor = jnp.linalg.cholesky(matrix, symmetrize_input=symmetrize_input)
    singular = ~jnp.isfinite(factor).all()
    if matrix.dtype == jnp.float32:
        # A pivot within the rounding error of scaling and subtraction
        # cannot distinguish a dependent coordinate from a positive one.
        singular |= jnp.any(
            jnp.diag(factor) ** 2 <= 2 * jnp.finfo(matrix.dtype).eps * jnp.diag(matrix)
        )
    safe = jnp.where(singular, jnp.eye(matrix.shape[0], dtype=matrix.dtype), factor)
    return safe, singular


def cholesky_solve(
    matrix: Array,
    rhs: Array,
    solve_additional_loads: Array | None = None,
    *,
    symmetrize_input: bool = True,
) -> tuple[Array, Array]:
    """Solve a symmetric positive definite system in one world.

    Args:
        matrix: Square coefficient matrix of shape ``(n, n)``.
        rhs: One load of shape ``(n,)`` or columns of shape ``(n, k)``.
        solve_additional_loads: Solve columns after the first when true or None. False returns zeros for those columns.
        symmetrize_input: Set to False when assembly already guarantees exact symmetry.

    Returns:
        Solution and a scalar failure flag. A failed factorization substitutes
        the identity before the triangular solves so the caller can mask the row.
    """
    if matrix.shape == (1, 1) and rhs.ndim == 1 and matrix.dtype == jnp.float64:
        pivot = matrix[0, 0]
        valid = (pivot > 0) & jnp.isfinite(pivot)
        root = jnp.sqrt(jnp.where(valid, pivot, 1.0))
        return (rhs / root) / root, ~valid
    safe, singular = _checked_cholesky(matrix, symmetrize_input=symmetrize_input)
    return _substitute_columns(safe, rhs, solve_additional_loads), singular


@partial(jax.custom_jvp, nondiff_argnums=(3,))
def implicit_solve(
    matrix: Array,
    rhs: Array,
    solve_additional_loads: Array | None = None,
    symmetrize_input: bool = True,
) -> Array:
    """Solve a positive definite system with a matrix action derivative.

    Args:
        matrix: Positive definite inertia of shape (nv, nv) in velocity order.
        rhs: One force or multiple force columns in velocity order.
        solve_additional_loads: Solve columns after the first when true or None. False returns zeros for those columns.
        symmetrize_input: Average the matrix before factoring unless assembly
            already guarantees symmetry.

    Returns:
        Accelerations with the same shape as the loads.
    """
    result, singular = cholesky_solve(
        matrix, rhs, solve_additional_loads, symmetrize_input=symmetrize_input
    )
    return jnp.where(singular, jnp.nan, result)


@implicit_solve.defjvp
def _solve_jvp(
    symmetrize_input: bool,
    primals: tuple[Array, Array, Array | None],
    tangents: tuple[Array, Array, Array | None],
) -> tuple[Array, Array]:
    """Apply the implicit function rule to the linear solve.

    Args:
        symmetrize_input: Use the same symmetry guarantee as the primal solve.
        primals: Inertia and net force.
        tangents: Their variations.

    Returns:
        Acceleration a and its variation computed by solving M da = dr - dM a.
    """
    matrix, rhs, solve_additional_loads = primals
    dm, dr, _ = tangents
    factor, singular = _checked_cholesky(matrix, symmetrize_input=symmetrize_input)
    a = jnp.where(
        singular, jnp.nan, _substitute_columns(factor, rhs, solve_additional_loads)
    )
    return a, _substitute_columns(factor, dr - dm @ a, solve_additional_loads)


def factor_block(matrix: Array) -> Array:
    """Factor a positive definite block using its static width.

    Args:
        matrix: Square local inertia with unit diagonal padding.

    Returns:
        Lower Cholesky factor. A failed pivot produces a nonfinite entry.
    """
    if matrix.shape[0] > 3:
        return jnp.linalg.cholesky(matrix)
    first = jnp.sqrt(jnp.where(matrix[0, 0] > 0, matrix[0, 0], jnp.nan))
    if matrix.shape[0] == 1:
        return first.reshape(1, 1)
    lower = (matrix[0, 1] + matrix[1, 0]) * (0.5 / first)
    pivot = matrix[1, 1] - lower * lower
    second = jnp.sqrt(jnp.where(pivot > 0, pivot, jnp.nan))
    if matrix.shape[0] == 2:
        return jnp.array([[first, 0.0], [lower, second]], dtype=matrix.dtype)
    # A complete planar strain block has one angular and two linear modes.
    # Keep the final pivot in the same computation as its coupling columns.
    left = (matrix[2, 0] + matrix[0, 2]) * (0.5 / first)
    middle = ((matrix[2, 1] + matrix[1, 2]) * 0.5 - lower * left) / second
    pivot = matrix[2, 2] - left * left - middle * middle
    third = jnp.sqrt(jnp.where(pivot > 0, pivot, jnp.nan))
    return jnp.array(
        [[first, 0.0, 0.0], [lower, second, 0.0], [left, middle, third]],
        dtype=matrix.dtype,
    )


def solve_block(factor: Array, rhs: Array) -> Array:
    """Apply an existing local Cholesky factor to one or more loads.

    Args:
        factor: Lower triangular factor of a local kinetic block.
        rhs: One vector or a matrix with one load per column.

    Returns:
        Solution with the same shape as the right hand side.
    """
    return solve_block_stages(factor, rhs)[1]


def solve_block_stages(factor: Array, rhs: Array) -> tuple[Array, Array]:
    """Solve both triangular systems and expose the forward substitution.

    Args:
        factor: Lower Cholesky factor L of the local kinetic block.
        rhs: One generalized load or a matrix of load columns.

    Returns:
        The forward substitution L⁻¹ rhs and the full solution (L Lᵀ)⁻¹ rhs.
    """
    if factor.shape[0] > 3:
        forward = jax.scipy.linalg.solve_triangular(factor, rhs, lower=True)
        solved = jax.scipy.linalg.solve_triangular(
            factor, forward, lower=True, trans="T"
        )
        return forward, solved
    first = rhs[0] / factor[0, 0]
    if factor.shape[0] == 1:
        return first[None], (first / factor[0, 0])[None]
    second = (rhs[1] - factor[1, 0] * first) / factor[1, 1]
    forward = (first, second)
    tail = ()
    if factor.shape[0] == 3:
        last = (rhs[2] - factor[2, 0] * first - factor[2, 1] * second) / factor[2, 2]
        forward += (last,)
        third = last / factor[2, 2]
        second -= factor[2, 1] * third
        first -= factor[2, 0] * third
        tail = (third,)
    second /= factor[1, 1]
    return jnp.stack(forward), jnp.stack(
        ((first - factor[1, 0] * second) / factor[0, 0], second, *tail)
    )


def factor_and_solve_block(matrix: Array, rhs: Array) -> tuple[Array, Array, Array]:
    """Factor a local kinetic matrix and apply both substitutions.

    Args:
        matrix: Symmetric positive definite block.
        rhs: A generalized load or a matrix of coupling and load columns.

    Returns:
        Lower factor, forward substitution and local solution.
    """

    def standard(matrix: Array, rhs: Array) -> tuple[Array, Array, Array]:
        """Use the separate factorization and substitution routines.

        Args:
            matrix: Local kinetic matrix.
            rhs: One load or a matrix of load columns.

        Returns:
            Lower factor, forward substitution and solution.
        """
        lower = factor_block(matrix)
        return lower, *solve_block_stages(lower, rhs)

    # One to three rows already have explicit formulas. Expand the remaining
    # small blocks on CUDA for both planar and spatial motion.
    if matrix.dtype == jnp.float64 and 3 < matrix.shape[0] <= 6:
        return jax.lax.platform_dependent(
            matrix, rhs, cuda=_factor_and_solve_small_block_cuda, default=standard
        )
    return standard(matrix, rhs)


def _factor_and_solve_small_block_cuda(
    matrix: Array, rhs: Array
) -> tuple[Array, Array, Array]:
    """Eliminate a block of four to six rows and its load columns together on CUDA.

    Args:
        matrix: Symmetric local inertia matrix.
        rhs: Local load or coupling and load columns.

    Returns:
        Lower factor and both substitution results.
    """
    width = matrix.shape[0]
    trailing = (matrix + matrix.T) * 0.5
    loads = rhs.reshape(width, -1)
    columns, forward = [], []
    for i in range(width):
        diagonal = trailing[0, 0]
        pivot = jnp.sqrt(jnp.where(diagonal > 0, diagonal, jnp.nan))
        column = trailing[1:, 0] / pivot
        columns.append(jnp.pad(jnp.append(pivot, column), (i, 0)))
        forward.append(loads[0] / pivot)
        trailing = trailing[1:, 1:] - column[:, None] * column[None, :]
        loads = loads[1:] - column[:, None] * forward[-1]
    lower = jnp.stack(columns, axis=1)
    result = list(forward)
    for i in reversed(range(width)):
        result[i] = result[i] / lower[i, i]
        for j in range(i):
            result[j] -= lower[i, j] * result[i]
    return (
        lower,
        jnp.stack(forward).reshape(rhs.shape),
        jnp.stack(result).reshape(rhs.shape),
    )


_Loads = TypeVar("_Loads")
_Factors = TypeVar("_Factors")


def solve_with_factors(
    factor: Callable[[Array, Array, _Loads], tuple[Array, _Factors]],
    solve: Callable[[_Factors, Array, Array], Array],
    residual: Callable[[Array, Array, _Loads, Array], Array],
    blocks: Array,
    transport: Array,
    loads: _Loads,
    extra_loads: Array | None = None,
    solve_additional_loads: Array | None = None,
) -> Array:
    """Keep the fused primal and apply its factors to residual variations.

    Args:
        factor: Eliminate inertia and loads together, returning solution and factors.
        solve: Apply saved factors and attachment maps to a new force.
        residual: Project inertial effort minus applied load at fixed acceleration.
        blocks: Original local kinetic matrices.
        transport: Motion maps from parent blocks to child boundaries.
        loads: Local efforts including the spatial boundary loads.
        extra_loads: Additional generalized loads in rows, without bias forces.
        solve_additional_loads: Solve columns after the first when true or None. False returns zeros for those columns.

    Returns:
        Generalized acceleration. The mixed rule reuses the same factors
        for both directions. Autodiff differentiates explicit elimination.
    """

    def forward(
        matrices: Array,
        maps: Array,
        forces: _Loads,
        rows: Array | None,
        required: Array | None,
    ) -> tuple[Array, _Factors]:
        """Condense the first load and reuse its factors for any extra rows.

        Args:
            matrices: Local kinetic blocks.
            maps: Boundary transforms.
            forces: Primary local and boundary loads.
            rows: Optional additional generalized load rows.
            required: Optional scalar predicate for the secondary solves.

        Returns:
            Solution vector or columns, and reusable local factors.
        """
        value, factors = factor(matrices, maps, forces)
        if rows is None:
            return value, factors
        if not rows.shape[0]:
            return value[:, None], factors
        apply = jax.vmap(solve, in_axes=(None, None, 0), out_axes=1)
        responses = (
            apply(factors, maps, rows)
            if required is None
            else jax.lax.cond(
                required,
                lambda: apply(factors, maps, rows),
                lambda: jnp.zeros_like(rows.T),
            )
        )
        return jnp.concatenate((value[:, None], responses), axis=1), factors

    if solve_policy.get() != "mixed":
        return forward(blocks, transport, loads, extra_loads, solve_additional_loads)[0]

    @jax.custom_jvp
    def implicit(
        matrices: Array,
        maps: Array,
        forces: _Loads,
        rows: Array | None,
        required: Array | None,
    ) -> Array:
        """Evaluate the primal without recording the elimination steps.

        Args:
            matrices: Local kinetic blocks.
            maps: Boundary transforms.
            forces: Primary local and boundary loads.
            rows: Additional generalized load rows.
            required: Optional scalar predicate for the secondary solves.

        Returns:
            Solution vector or columns.
        """
        return forward(matrices, maps, forces, rows, required)[0]

    @implicit.defjvp
    def differentiate(
        primals: tuple[Array, ...], tangents: tuple[Array, ...]
    ) -> tuple[Array, Array]:
        """Differentiate force balance with the solutions held fixed.

        Args:
            primals: Original blocks, maps, primary loads and additional rows.
            tangents: Their variations.

        Returns:
            Solutions and their variations sharing the same symmetric solve.
        """
        matrices, maps, forces, rows, required = primals
        value, factors = forward(*primals)
        zero = jax.tree.map(jnp.zeros_like, forces)

        def balance(
            blocks: Array, transport: Array, loads: _Loads, extra: Array | None
        ) -> Array:
            """Evaluate the residual of each independent system.

            Args:
                blocks: Local inertia matrices.
                transport: Attachment maps.
                loads: Primary loads including bias.
                extra: Additional generalized loads without bias.

            Returns:
                One residual per solution column.
            """
            if extra is None:
                return residual(blocks, transport, loads, value)
            first = residual(blocks, transport, loads, value[:, 0])
            if not extra.shape[0]:
                return first[:, None]
            action = jax.vmap(lambda x: residual(blocks, transport, zero, x))
            return jnp.concatenate(
                (first[:, None], (action(value[:, 1:].T) - extra).T), axis=1
            )

        _, change = jax.jvp(balance, primals[:4], tangents[:4])

        def variation(rhs: Array) -> Array:
            """Apply the saved inverse to one residual variation.

            Args:
                rhs: Negative directional derivative of force balance.

            Returns:
                One solution variation.
            """
            return jax.lax.custom_linear_solve(
                lambda x: residual(matrices, maps, zero, x),
                rhs,
                solve=lambda _, b: solve(factors, maps, b),
                symmetric=True,
            )

        tangent = (
            variation(-change) if rows is None else jax.vmap(variation, 1, 1)(-change)
        )
        if required is not None:
            tangent = jnp.concatenate(
                (tangent[:, :1], jnp.where(required, tangent[:, 1:], 0)), axis=1
            )
        return value, tangent

    return implicit(blocks, transport, loads, extra_loads, solve_additional_loads)


def small_matrix_product(left: Array, right: Array) -> Array:
    """Contract small spatial matrices in the surrounding elementwise computation.

    Args:
        left: Matrix with shape (..., m, k).
        right: Matrix with shape (..., k, n) and broadcastable leading axes.

    Returns:
        Matrix product with shape (..., m, n).
    """
    return jnp.sum(left[..., None] * right[..., None, :, :], axis=-2)


def motion_matrix_product(left: Array, right: Array) -> Array:
    """Multiply matrices for pose and motion propagation.

    Preserve the explicit FP32 reduction order because rotation errors
    accumulate along a chain. Use native multiplication for FP64 on CPU and
    fuse the small products with the surrounding expressions on GPU.

    Args:
        left: Matrix with shape (..., m, k).
        right: Matrix with shape (..., k, n) and broadcastable batch axes.

    Returns:
        Matrix product with shape (..., m, n).
    """
    if left.dtype == jnp.float32:
        return small_matrix_product(left, right)
    return jax.lax.platform_dependent(
        left, right, cpu=jnp.matmul, default=small_matrix_product
    )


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
