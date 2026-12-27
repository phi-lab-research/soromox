"""Derivative products in JAX."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.execution.derivative_cases import check_products


@pytest.mark.parametrize("solver", ["recursive", "dense"])
def test_products(
    solver: str,
) -> None:
    """Check articulated dynamics and filtered actuator products on JAX.

    Args:
        solver: Forward dynamics method.
    """
    with jax.enable_x64(True), jax.default_device(jax.devices("cpu")[0]):
        check_products(
            lambda m: m.prepare(
                forward_dynamics_solver=solver,
                backend="jax",
                device="cpu",
                num_worlds=2,
                dtype="float64",
            ),
            jnp.asarray,
            np.asarray,
        )
