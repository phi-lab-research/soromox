"""Solve the unconstrained manipulator equation in one JAX world."""

import jax
import jax.numpy as jnp
from jax import Array

from ...mechanics import DynamicsTerms


def eval_forward_dynamics(
    terms: DynamicsTerms[Array], tau: Array
) -> tuple[Array, Array]:
    """Solve for generalized acceleration using a Cholesky factorization.

    Args:
        terms: Inertia and compensation forces in generalized coordinates.
        tau: Applied generalized effort of shape ``(nv,)``.

    Returns:
        Acceleration of shape ``(nv,)`` and a scalar singularity flag.
        The query masks the placeholder solution if factorization fails.
    """
    factor = jnp.linalg.cholesky(terms.inertia_matrix)
    singular = ~jnp.isfinite(factor).all()
    safe = jnp.where(singular, jnp.eye(tau.size, dtype=tau.dtype), factor)
    rhs = tau - terms.coriolis_force - terms.gravity_force - terms.passive_force
    return jax.scipy.linalg.cho_solve((safe, True), rhs), singular


def eval_inverse_dynamics(terms: DynamicsTerms[Array], acceleration: Array) -> Array:
    """Compute the effort needed for a prescribed acceleration.

    Args:
        terms: Inertia and compensation forces in generalized coordinates.
        acceleration: Generalized acceleration of shape ``(nv,)``.

    Returns:
        Total generalized effort of shape ``(nv,)`` before actuator allocation.
    """
    return (
        terms.inertia_matrix @ acceleration
        + terms.coriolis_force
        + terms.gravity_force
        + terms.passive_force
    )
