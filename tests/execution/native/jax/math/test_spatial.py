"""Angular first spatial component conventions."""

import jax.numpy as jnp
import numpy as np

from soromox.execution.jax.math.spatial import angular_part, linear_part


def test_spatial_components() -> None:
    """Keep the column axis of spatial Jacobians and support individual twists."""
    matrix = jnp.arange(12).reshape(6, 2)
    for x in (matrix, matrix[:, 1]):
        np.testing.assert_array_equal(angular_part(x), x[:3])
        np.testing.assert_array_equal(linear_part(x), x[3:])
