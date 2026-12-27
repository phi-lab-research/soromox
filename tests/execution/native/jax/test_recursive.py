"""Native recursive dynamics."""

import jax
import numpy as np

from tests.execution.recursive_cases import check_recursion


def test_recursion() -> None:
    """Exercise JAX recursive dynamics."""
    with jax.enable_x64(True):
        check_recursion("jax", "cpu", np.asarray)
