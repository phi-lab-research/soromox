"""Native floating base motion."""

import jax
import numpy as np

from tests.execution.base_cases import check_base


def test_base():
    """Exercise JAX roots."""
    with jax.enable_x64(True):
        check_base("jax", "cpu", np.asarray)
