"""Check projected elastic operators independently of the dynamics algorithm."""

import jax
import jax.numpy as jnp
import numpy as np

from tests.cases.mechanisms import bending_rod


def test_projected_bending_energy() -> None:
    """Compare energy, passive effort and stiffness with Legendre orthogonality."""
    with jax.enable_x64(True):
        model = bending_rod(rolling=False, order=3, points=8)
        runtime = model.prepare(backend="jax", dtype="float64", num_worlds=2)
        params = runtime.parameters()
        displacement = jnp.array([[0.05, -0.1, 0.2, 0.03]])
        state = runtime.state(params, q=displacement)
        stiffness = runtime.stiffness_matrix(params, state)
        expected = stiffness[0, 0, 0] / (2 * np.arange(4) + 1)
        np.testing.assert_allclose(stiffness[0], np.diag(expected), atol=1e-13)
        effort = runtime.passive_force(params, state)
        np.testing.assert_allclose(
            effort, jnp.broadcast_to(displacement * expected, effort.shape)
        )
        energy = runtime.elastic_energy(params, state)
        np.testing.assert_allclose(energy, 0.5 * jnp.sum(displacement**2 * expected))
