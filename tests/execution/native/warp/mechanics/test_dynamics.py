"""Native mechanics on the CPU and each available GPU."""

from collections.abc import Callable

import numpy as np
import pytest
import warp as wp

from soromox import ModelRuntime
from soromox import model as sm
from soromox.execution.warp import api
from tests.cases.mechanisms import (
    compliant_arm,
    filtered_flexor,
    rotary_stage,
    serial_model,
)
from tests.execution.mechanical_cases import (
    ROD_DYNAMICS_CASES,
    check_planar_dynamics,
    check_rod_dynamics,
)


@pytest.mark.parametrize("solver", ["dense", "recursive"])
def test_mixed_inverse_dynamics(device: str, solver: str) -> None:
    """Recover per-model accelerations and keep diagnostic rows in world order.

    Args:
        device: Warp device alias.
        solver: Forward method shared across both groups.
    """
    arm = compliant_arm().build()
    rod = filtered_flexor().build(spatial_discretization=sm.GVS.legendre(order=0))
    run = ModelRuntime.from_models(
        [arm, rod, arm, rod],
        backend="warp",
        device=device,
        dtype="float64",
        forward_dynamics_solver=solver,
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


def test_variable_width_scratch(device: str) -> None:
    """Check scratch reuse for interleaved chains across the six velocity boundary.

    Args:
        device: Native test device.

    Returns:
        None. Verify heterogeneous results after editing physical parameters.
    """
    chain = serial_model()
    rigid = rotary_stage().build()
    runtime = ModelRuntime.from_models(
        [chain, rigid, chain], backend="warp", device=device, dtype="float64"
    )
    params = runtime.parameters()
    state = runtime.state(params)
    desired = {
        model: wp.ones(
            (1, model.num_generalized_velocities), dtype=wp.float64, device=device
        )
        for model in runtime.groups
    }
    scratch = api.allocate_workspace(runtime, "forward_dynamics")
    out = api.allocate_output(runtime, "forward_dynamics")
    pointers = [group.dynamics_workspace.terms.ptr for group in scratch.groups.values()]
    for length in (0.17, 0.23):
        params = params.at[chain][chain.spec.root].set(
            length=wp.array([length], dtype=wp.float64, device=device)
        )
        load = runtime.inverse_dynamics(params, state, desired)
        actual = runtime.forward_dynamics(
            params, state, external_force=load, workspace=scratch, out=out
        )
        assert actual is out
        assert pointers == [
            group.dynamics_workspace.terms.ptr for group in scratch.groups.values()
        ]
        for model in runtime.groups:
            np.testing.assert_allclose(actual[model].numpy(), 1, atol=1e-6)


@pytest.mark.parametrize("solver", ["dense", "recursive"])
@pytest.mark.parametrize("case", ROD_DYNAMICS_CASES)
def test_rod(device: str, case: Callable, solver: str) -> None:
    """Check forward and inverse dynamics on both Warp devices.

    Args:
        device: Warp device alias.
        case: Serial rod model factory.
        solver: Forward dynamics algorithm.
    """
    run = case().prepare(
        backend="warp",
        device=device,
        num_worlds=2,
        dtype="float64",
        forward_dynamics_solver=solver,
    )
    check_rod_dynamics(run, lambda x: x.numpy())


@pytest.mark.parametrize("solver", ["dense", "recursive"])
@pytest.mark.parametrize("rolling", [False, True])
def test_planar_dynamics(device: str, solver: str, rolling: bool) -> None:
    """Compare planar and spatial dynamics with the selected solver.

    Args:
        device: Warp device alias.
        solver: Forward dynamics algorithm.
        rolling: Mount on a rotating base when true.
    """
    check_planar_dynamics(
        lambda m: m.prepare(
            backend="warp",
            device=device,
            dtype="float64",
            forward_dynamics_solver=solver,
        ),
        lambda x: x.numpy(),
        rolling=rolling,
    )
