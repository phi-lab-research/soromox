"""Fixed polynomial values and directional derivatives."""

import jax
import jax.numpy as jnp
import numpy as np

from soromox.execution.jax.math.polynomials import horner


def test_horner() -> None:
    """Check ascending coefficients and the derivative at zero under JIT."""
    x = jnp.array([-1.5, 0.0, 2.0])
    evaluate = jax.jit(lambda t: horner(t, (2.0, -3.0, 0.5)))
    value, slope = jax.jvp(evaluate, (x,), (jnp.ones_like(x),))
    np.testing.assert_allclose(value, 2 - 3 * x + 0.5 * x**2)
    np.testing.assert_allclose(slope, x - 3)
    constant, zero = jax.jvp(lambda t: horner(t, (2.0,)), (x,), (x,))
    np.testing.assert_array_equal(constant, jnp.full_like(x, 2.0))
    np.testing.assert_array_equal(zero, jnp.zeros_like(x))
