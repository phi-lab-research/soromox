"""Native mechanics on the CPU and each available GPU."""

import numpy as np
import pytest
import warp as wp

from soromox import ModelRuntime
from soromox import model as sm
from soromox.execution.warp import api
from tests.cases.mechanisms import compliant_arm, filtered_flexor


def test_mixed_inverse_dynamics(device: str) -> None:
    """Recover per-model accelerations and keep diagnostic rows in world order.

    Args:
        device: Warp device alias.
    """
    arm = compliant_arm().build()
    rod = filtered_flexor().build(spatial_discretization=sm.GVS.legendre(order=0))
    run = ModelRuntime.from_models(
        [arm, rod, arm, rod], backend="warp", device=device, dtype="float64"
    )
    params = run.parameters()
    state = run.state(params)
    desired = {
        arm: wp.array([[1.0, -1.0], [2.0, 0.5]], dtype=wp.float64, device=device),
        rod: wp.ones((1, 6), dtype=wp.float64, device=device),
    }
    dest = api.allocate_output(run, "inverse_dynamics")
    load = run.inverse_dynamics(params, state, desired, out=dest)
    assert load is dest
    result = run.forward_dynamics(params, state, external_force=load)
    np.testing.assert_allclose(result[arm].numpy(), desired[arm].numpy(), atol=1e-10)
    np.testing.assert_allclose(result[rod].numpy(), np.ones((2, 6)), atol=1e-9)
    out = api.allocate_output(run, "dynamics_terms")
    terms = run.dynamics_terms(params, state, out=out)
    assert terms is out
    assert terms[arm].inertia_matrix.shape == (2, 2, 2)
    assert terms[rod].inertia_matrix.shape == (2, 6, 6)
    with pytest.raises(ValueError, match="each distinct model"):
        run.inverse_dynamics(params, state, {arm: desired[arm]})
    desired[arm] = wp.array(
        [[1.0, 0.0], [float("nan"), 0.0]], dtype=wp.float64, device=device
    )
    _, status = run.inverse_dynamics(params, state, desired, errors="return")
    np.testing.assert_array_equal(status.code.numpy(), [0, 0, 1, 0])
