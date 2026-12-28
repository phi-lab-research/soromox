"""Warp integration tests."""

from unittest.mock import patch

import numpy as np
import pytest
import warp as wp

import soromox as smx
from soromox import model as sm
from tests.cases.mechanisms import filtered_flexor
from tests.execution.integration_cases import check_custom_method, check_steps, rotor


@pytest.mark.parametrize("solver", ["dense", "recursive"])
def test_fixed_steps(device: str, solver: str) -> None:
    """Check repeated launches and rollback.

    Args:
        device: CPU or CUDA.
        solver: Forward method used at each integration stage.
    """
    run = rotor().prepare(
        backend="warp",
        device=device,
        num_worlds=2,
        dtype="float64",
        forward_dynamics_solver=solver,
    )
    check_steps(
        run, lambda x: wp.array(x, dtype=wp.float64, device=device), lambda x: x.numpy()
    )


@pytest.mark.parametrize(
    "method, count", [(smx.RK4(), 4), (smx.SemiImplicitEuler(), 1)]
)
def test_stage_storage(device: str, method: smx.IntegrationMethod, count: int) -> None:
    """Check that a longer rollout reuses trial states and physical tables.

    Args:
        device: CPU or CUDA device.
        method: Explicit or partitioned method.
        count: Required rate and trial slots.
    """
    runtime = rotor().prepare(backend="warp", device=device, num_worlds=2)
    solver = runtime.integrator(method, dt=0.0001)
    params = runtime.parameters()
    state = runtime.state(
        params, actuator_state=wp.array([[0.25]], dtype=wp.float32, device=device)
    )
    control = runtime.control(motor=wp.array([[1.0]], dtype=wp.float32, device=device))
    solver.rollout(params, state, control, duration=0.0001)
    storage = solver._scratch.rollout.scratch
    assert len(storage.stages) == len(storage.trials) == count
    assert len({s.acceleration.ptr for s in storage.stages}) == count
    assert len({s.q.ptr for s in storage.trials}) == count
    counts = []
    for duration in (0.0001, 0.0008):
        with patch.object(wp, "empty_like", wraps=wp.empty_like) as allocations:
            result = solver.rollout(params, state, control, duration=duration)
        assert solver._scratch.rollout.scratch is storage
        counts.append(allocations.call_count)
        assert result.continuation.state.v.numpy()[0, 0] > 0.0
    assert counts[0] == counts[1]


@pytest.mark.parametrize("order", [0, 1])
def test_prepared_rod(device: str, order: int) -> None:
    """Compare repeated rollouts with fresh steps on a tendon driven rod.

    Args:
        device: CPU or CUDA device.
        order: Polynomial order of the active bending component.
    """
    model = filtered_flexor().build(
        spatial_discretization=sm.GVS.legendre(
            order=order, strain_components=("kappa_z",)
        )
    )
    run = model.prepare(backend="warp", device=device, num_worlds=2, dtype="float64")
    link = model.spec.root
    motor = model.spec.actuators[0]
    solver = run.integrator(smx.RK4(), dt=0.0001)
    params = run.parameters()
    state = run.state(params)
    control = run.control(flexor=wp.array([[1.0]], dtype=wp.float64, device=device))
    first = solver.rollout(params, state, control, duration=0.0003, save_at=[0, 0.0002])
    before = first.state.v.numpy().copy()
    endpoint = first.continuation.state.v.numpy().copy()
    edited = params.at[link].set(
        length=wp.array([0.17, 0.22], dtype=wp.float64, device=device)
    )
    commands = control.at[motor].set(
        u=wp.array([[2.0], [0.5]], dtype=wp.float64, device=device)
    )
    initial = run.state(
        edited, q=wp.array([[0.03] * (order + 1)], dtype=wp.float64, device=device)
    )
    for p, u in ((edited, commands), (edited, commands), (params, control)):
        # A compatible rollout should use only its previously typed launches.
        with patch.object(wp, "launch", side_effect=AssertionError):
            result = solver.rollout(
                p, initial, u, duration=0.0004, save_at=[0.0001, 0.0004]
            )
        current = initial
        for i in range(4):
            current = solver.step(p, current, u)
            if i in (0, 3):
                np.testing.assert_allclose(
                    result.state.v.numpy()[:, i // 3], current.v.numpy(), atol=1e-12
                )
        for name in ("q", "v", "time", "actuator_state"):
            np.testing.assert_allclose(
                getattr(result.continuation.state, name).numpy(),
                getattr(current, name).numpy(),
                atol=1e-12,
            )
        edited[link].length.fill_(0.19)
        commands[motor].u.fill_(1.4)
    np.testing.assert_array_equal(first.state.v.numpy(), before)
    np.testing.assert_array_equal(first.continuation.state.v.numpy(), endpoint)
    np.testing.assert_allclose(first.times.numpy(), [[0, 0.0002], [0, 0.0002]])


def test_restart_and_recovery(device: str) -> None:
    """Reset failure codes for new calls and propagate a failed continuation.

    Args:
        device: CPU or CUDA device.
    """
    run = rotor().prepare(backend="warp", device=device, num_worlds=2)
    params = run.parameters()
    state = run.state(params)
    solver = run.integrator(smx.SemiImplicitEuler(), dt=0.0001)
    control = run.control(
        motor=wp.array([[1.0], [np.nan]], dtype=wp.float32, device=device)
    )
    first, failure = solver.rollout(
        params, state, control, duration=0.0003, errors="return"
    )
    control[run.models[0].spec.actuators[0]].u.fill_(2.0)
    resumed, status = solver.resume(
        first.continuation, params, control, duration=0.0002, errors="return"
    )
    assert status.code.numpy()[1] != 0
    np.testing.assert_allclose(resumed.times.numpy()[:, 0], [0.0005, 0])
    recovered = solver.rollout(params, state, control, duration=0.0004, save_dt=0.0002)
    np.testing.assert_allclose(recovered.times.numpy()[:, -1], 0.0004)
    np.testing.assert_array_equal(recovered.continuation.valid.numpy(), [True, True])
    np.testing.assert_array_equal(first.continuation.valid.numpy(), [True, False])
    assert failure.code.numpy()[1] != 0
    assert np.all(recovered.continuation.state.v.numpy() > 0)
    passive = solver.rollout(params, state, duration=0.0004)
    np.testing.assert_array_equal(passive.continuation.state.v.numpy(), 0.0)


def test_stream_rebind(device: str) -> None:
    """Exercise a different Warp stream with the same integrator.

    Args:
        device: CPU or CUDA device.
    """
    if not wp.get_device(device).is_cuda:
        pytest.skip("CUDA streams require a GPU")
    run = rotor().prepare(backend="warp", device=device, num_worlds=2)
    params = run.parameters()
    solver = run.integrator(smx.RK4(), dt=0.0001)
    state = run.state(params)
    control = run.control(motor=wp.array([[1.0]], dtype=wp.float32, device=device))
    expected = solver.rollout(params, state, control, duration=0.0003)
    original = solver._scratch.rollout
    with wp.ScopedStream(wp.Stream(device)):
        actual = solver.rollout(params, state, control, duration=0.0003)
        assert solver._scratch.rollout is not original
    np.testing.assert_allclose(actual.state.q.numpy(), expected.state.q.numpy())


def test_grouped_rollout(device: str) -> None:
    """Keep model groups and global status rows aligned through repeated steps.

    Args:
        device: CPU or CUDA device.
    """
    a = rotor()
    b = filtered_flexor().build(
        spatial_discretization=sm.GVS.legendre(order=1, strain_components=("kappa_z",))
    )
    run = smx.ModelRuntime.from_models([a, b, a], backend="warp", device=device)
    params = run.parameters()
    state = run.state(params)
    solver = run.integrator(smx.RK4(), dt=0.0001)
    drive = a.spec.actuators[0]
    control = (
        run.control()
        .at[a][drive]
        .set(u=wp.array([[1.0], [np.nan]], dtype=wp.float32, device=device))
    )
    control[b][b.spec.actuators[0]].u.fill_(0.4)
    output, status = solver.rollout(
        params, state, control, duration=0.0003, errors="return"
    )
    np.testing.assert_array_equal(status.code.numpy() != 0, [False, False, True])
    np.testing.assert_allclose(output.times[a][:, 0].numpy(), [0.0003, 0])
    np.testing.assert_allclose(output.times[b].numpy(), 0.0003)
    control[a][drive].u.fill_(1.0)
    fresh = solver.rollout(params, state, control, duration=0.0003)
    for _ in range(3):
        state = solver.step(params, state, control)
    for model in (a, b):
        np.testing.assert_allclose(
            fresh.continuation.state[model].v.numpy(), state[model].v.numpy(), atol=1e-9
        )


def test_custom_method(device: str) -> None:
    """Exercise custom formulas with independent Warp stage storage.

    Args:
        device: CPU or CUDA device.
    """
    run = rotor().prepare(backend="warp", device=device, num_worlds=2, dtype="float64")
    check_custom_method(
        run, lambda x: wp.array(x, dtype=wp.float64, device=device), lambda x: x.numpy()
    )
