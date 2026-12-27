"""Linear solves for JAX arrays."""

import jax
import jax.numpy as jnp
from jax import Array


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
