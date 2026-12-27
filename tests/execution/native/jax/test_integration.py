"""JAX integration tests."""

import jax
import jax.numpy as jnp
import numpy as np

from tests.execution.integration_cases import check_steps, rotor


def test_fixed_steps():
    """Check the CPU scan and rollback."""
    with jax.enable_x64(True), jax.default_device(jax.devices("cpu")[0]):
        run = rotor().prepare(
            backend="jax", device="cpu", num_worlds=2, dtype="float64"
        )
        check_steps(run, jnp.asarray, np.asarray)
