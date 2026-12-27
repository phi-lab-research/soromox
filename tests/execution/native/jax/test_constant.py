"""Native constant strain."""

import jax
import numpy as np

from tests.execution.constant_cases import check_constant


def test_constant():
    """Exercise JAX constant strain."""
    with jax.enable_x64(True):
        check_constant("jax", "cpu", np.asarray)
