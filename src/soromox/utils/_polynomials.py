"""Scalar polynomials for JAX arrays."""

from functools import partial

import jax
import jax.numpy as jnp
from jax import Array


@partial(jax.custom_jvp, nondiff_argnums=(1,))
def horner(x: Array, coefficients: tuple[float, ...]) -> Array:
    """Evaluate a fixed polynomial with coefficients in ascending degree order."""
    value = coefficients[-1]
    for coefficient in reversed(coefficients[:-1]):
        value = value * x + coefficient
    return value if len(coefficients) > 1 else jnp.full_like(x, value)


@horner.defjvp
def _horner_jvp(coefficients, primals, tangents):
    """Differentiate the static table to keep Hessian traces linear in degree."""
    (x,), (dx,) = primals, tangents
    derivative = tuple(k * v for k, v in enumerate(coefficients) if k)
    slope = horner(x, derivative) if derivative else jnp.zeros_like(x)
    return horner(x, coefficients), slope * dx
