"""Native material profiles."""

import jax
import numpy as np

from tests.execution.constitutive_cases import check_observables


def test_observables() -> None:
    """Exercise JAX observables."""
    with jax.enable_x64(True):
        check_observables("jax", "cpu", np.asarray)
