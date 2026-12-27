"""Native floating base motion."""

import jax
import numpy as np

from soromox import model as sm
from tests.execution.base_cases import check_base, check_configuration_rows
from tests.execution.integration_cases import rotor


def test_base() -> None:
    """Exercise JAX roots."""
    with jax.enable_x64(True):
        check_base("jax", "cpu", np.asarray)


def test_configuration_rows() -> None:
    """Broadcast shared configurations and velocities on JAX."""
    with jax.enable_x64(True):
        check_configuration_rows("jax", "cpu", np.asarray)


def test_traced_configuration_difference() -> None:
    """Return invalid rotation markers inside jit without reading a tracer."""
    model = sm.ModelSpec(rotor().spec.root, root_joint=sm.JointSpec.free()).build()
    run = model.prepare(backend="jax", device="cpu", num_worlds=2)
    q = run.state(run.parameters()).q
    target = run.import_arrays(
        np.array([[0, 0, 1, 0, 0, 0, 0], [0, 0, 0, 1, 1, 0, 0]], dtype=np.float32)
    )
    displacement = jax.jit(run.configuration_difference)(q, target)
    assert np.isnan(displacement[0, :3]).all()
    np.testing.assert_allclose(displacement[1], [0, 0, 0, 1, 0, 0])
