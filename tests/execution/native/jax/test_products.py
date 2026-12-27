"""Derivative products in JAX."""

import jax
import jax.numpy as jnp
import numpy as np

from tests.execution.derivative_cases import check_products


def test_products():
    """Exercise the two physical references with JAX arrays."""
    with jax.enable_x64(True), jax.default_device(jax.devices("cpu")[0]):
        check_products(
            lambda m: m.prepare(
                backend="jax", device="cpu", num_worlds=2, dtype="float64"
            ),
            jnp.asarray,
            np.asarray,
        )
