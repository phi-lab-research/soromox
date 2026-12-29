"""Constraint equations in JAX."""

import jax
import numpy as np

from tests.execution.constraint_cases import check_constraints


def test_constraints() -> None:
    """Check simultaneous rank deficient closure equations."""
    with jax.enable_x64(True), jax.default_device(jax.devices("cpu")[0]):
        check_constraints(
            lambda m: m.prepare(
                backend="jax", device="cpu", num_worlds=2, dtype="float64"
            ),
            np.asarray,
        )
