"""Native planar motion."""

import jax
import numpy as np

from tests.execution.planar_cases import check_planar


def test_planar() -> None:
    """Exercise JAX planar motion."""
    with jax.enable_x64(True):
        check_planar("jax", "cpu", np.asarray)
