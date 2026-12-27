"""Native floating base motion."""

import numpy as np
import pytest
import warp as wp

import soromox as smx
from soromox import model as sm
from tests.execution.base_cases import check_base, check_configuration_rows
from tests.execution.integration_cases import rotor


def test_base(device: str) -> None:
    """Exercise Warp roots.

    Args:
        device: Execution device.
    """
    check_base("warp", device, lambda x: x.numpy())


def test_prepared_free_base(device: str) -> None:
    """Reuse configuration rate, normalization and retraction commands.

    Args:
        device: CPU or CUDA device.
    """
    model = sm.ModelSpec(rotor().spec.root, root_joint=sm.JointSpec.free()).build()
    run = model.prepare(backend="warp", device=device, dtype="float64")
    params = run.parameters()
    for method in (smx.SemiImplicitEuler(), smx.RK4()):
        solver = run.integrator(method, dt=0.01)
        for spin in (1.0, -0.3):
            v = wp.array(
                [[0.0, 0.0, spin, 0.5, 0.0, 0.0]], dtype=wp.float64, device=device
            )
            state = run.state(params, v=v)
            output = solver.rollout(params, state, duration=0.03)
            for _ in range(3):
                state = solver.step(params, state)
            np.testing.assert_allclose(
                output.continuation.state.q.numpy(), state.q.numpy(), atol=1e-12
            )


def test_configuration_rows(device: str) -> None:
    """Check shared rows and reject mixed configuration layouts.

    Args:
        device: Warp device name.
    """
    check_configuration_rows("warp", device, lambda values: values.numpy())
    free = sm.ModelSpec(rotor().spec.root, root_joint=sm.JointSpec.free()).build()
    run = smx.ModelRuntime.from_models([free, rotor()], backend="warp", device=device)
    state = run.state(run.parameters())
    with pytest.raises(smx.UnsupportedQueryError, match="share one model"):
        run.configuration_derivative(state[free].q, state[free].v)


def test_captured_configuration_difference(device: str) -> None:
    """Replay a free root difference on changed inputs without a host read.

    Args:
        device: Warp device name.
    """
    if device == "cpu":
        pytest.skip("Graph capture requires CUDA")
    model = sm.ModelSpec(rotor().spec.root, root_joint=sm.JointSpec.free()).build()
    run = model.prepare(backend="warp", device=device)
    q = run.state(run.parameters()).q
    target = wp.clone(q)
    run.configuration_difference(q, target)
    with wp.ScopedCapture(device=device) as capture:
        displacement = run.configuration_difference(q, target)
    target.assign(np.array([[0, 0, 1, 0, 0, 0, 0]], dtype=np.float32))
    wp.capture_launch(capture.graph)
    assert np.isnan(displacement.numpy()[0, :3]).all()
    target.assign(np.array([[0, 0, 0, 1, 0.5, 0, 0]], dtype=np.float32))
    wp.capture_launch(capture.graph)
    np.testing.assert_allclose(displacement.numpy(), [[0, 0, 0, 0.5, 0, 0]])
