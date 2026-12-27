"""Actuator projection in JAX."""

import jax
import jax.numpy as jnp
import numpy as np

from tests.execution.actuation_cases import check_actuation


def test_actuation():
    """Exercise the two physical references with JAX arrays."""
    with jax.enable_x64(True), jax.default_device(jax.devices("cpu")[0]):
        check_actuation(
            lambda m: m.prepare(
                backend="jax", device="cpu", num_worlds=2, dtype="float64"
            ),
            jnp.asarray,
            np.asarray,
        )
