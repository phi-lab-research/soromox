"""Geometry with a JAX installation."""

import jax
import numpy as np

from tests.execution.geometry_cases import check_geometry


def test_geometry():
    """Check mechanical frames and sections."""
    with jax.enable_x64(True), jax.default_device(jax.devices("cpu")[0]):
        check_geometry(
            lambda m, n: m.prepare(
                backend="jax", device="cpu", dtype="float64", num_worlds=n
            ),
            np.asarray,
        )
