"""Generalized load solves with shared inertia factors."""

import jax.numpy as jnp
import numpy as np

from soromox.execution.jax.mechanics.inertia_solve import solve_generalized_loads


def test_generalized_loads() -> None:
    """Preserve each world's inertia and return one acceleration column per load."""
    inertia = jnp.array([[1.0, 2.0], [4.0, 8.0]])
    loads = jnp.arange(12.0).reshape(2, 3, 2)
    accelerations = solve_generalized_loads(lambda load: load / inertia, loads)
    np.testing.assert_array_equal(
        inertia[..., None] * accelerations, loads.swapaxes(-2, -1)
    )
    single = solve_generalized_loads(lambda load: load / inertia[0], loads[0])
    np.testing.assert_array_equal(single, accelerations[0])
