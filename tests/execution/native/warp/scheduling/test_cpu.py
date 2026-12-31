"""Check independent CPU replay and the lifetime of partition workspaces."""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager
from threading import Barrier, Event
from unittest.mock import patch

import numpy as np
import pytest

import soromox as smx
from soromox import model as sm
from soromox.execution.integration import Rollout
from soromox.execution.warp.integration import fixed
from soromox.execution.warp.scheduling.cpu import capture
from soromox.execution.warp.scheduling.cpu.partitions import world_ranges
from soromox.execution.warp.status import WarpStatus
from tests.cases.mechanisms import rotary_stage
from tests.execution.integration_cases import rotor


def test_cpu_ranges() -> None:
    """Distribute the remainder without losing or duplicating a world."""
    assert world_ranges(7, 3) == (slice(0, 2), slice(2, 4), slice(4, 7))
    assert world_ranges(2, 9) == (slice(0, 1), slice(1, 2))


@pytest.mark.parametrize("solver", ["dense", "recursive"])
def test_cpu_activation_replay(solver: str) -> None:
    """Isolate activation and failed restarts across uneven CPU partitions.

    Args:
        solver: Forward dynamics algorithm.
    """
    spec = rotary_stage()
    stop = sm.CoordinateConstraint(
        "stop", spec.joints[1].coordinate(), 0.0, relation="upper"
    )
    model = spec.with_constraints(stop).build()
    run = model.prepare(
        backend="warp",
        device="cpu",
        dtype="float64",
        num_worlds=7,
        num_threads=3,
        forward_dynamics_solver=solver,
    )
    params = run.parameters()
    dt = 1e-4
    method = run.integrator(smx.LinearlyImplicitEuler(), dt=dt)
    q = np.zeros((7, 2))
    q[:, 1] = -0.1
    v = np.zeros_like(q)
    v[:, 1] = 1.0
    state = run.state(params, q=run.import_arrays(q), v=run.import_arrays(v))
    with (
        patch.object(fixed, "capture_step", wraps=fixed.capture_step) as record,
        patch.object(fixed, "run_world_ranges", wraps=fixed.run_world_ranges) as join,
    ):
        free = method.rollout(params, state, duration=dt)
        assert record.call_count == 2 * 3
        assert join.call_count == 1
        q[[2, 5], 1] = -0.5 * dt
        state.q.assign(q)
        hit = method.rollout(params, state, duration=5 * dt, save_at=[0, dt, 3 * dt])
        assert join.call_count == 2
        assert record.call_count == 6
        np.testing.assert_array_equal(hit.state.q.numpy()[:, 0], q)
        np.testing.assert_allclose(
            hit.continuation.state.q.numpy()[[2, 5], 1], 0, atol=1e-10
        )
        assert np.all(free.continuation.state.q.numpy()[:, 1] < -0.09)
        valid = np.ones(7, dtype=bool)
        valid[[0, 4]] = False
        hit.continuation.valid.assign(valid)
        resumed, status = method.resume(
            hit.continuation, params, duration=dt, errors="return"
        )
        np.testing.assert_array_equal(resumed.continuation.valid.numpy(), valid)
        np.testing.assert_array_equal(status.world_id.numpy(), np.arange(7))
        assert join.call_count == 3
        assert record.call_count == 6


def test_cpu_command_variants() -> None:
    """Record one recurring step per worker and command signature."""
    run = rotor().prepare(backend="warp", device="cpu", num_worlds=5, num_threads=2)
    params = run.parameters()
    state = run.state(params)
    control = run.control()
    control.motor.fill_(1.0)
    solver = run.integrator(smx.LinearlyImplicitEuler(), dt=0.0001)
    with patch.object(fixed, "capture_step", wraps=fixed.capture_step) as record:
        for scale in (1.0, 2.0):
            passive = solver.rollout(params, state, duration=0.0003)
            control.motor.fill_(scale)
            driven = solver.rollout(params, state, control, duration=0.0003)
            np.testing.assert_array_equal(passive.continuation.state.v.numpy(), 0)
            velocity = driven.continuation.state.v.numpy()
            if scale == 1:
                reference = velocity.copy()
                assert (reference > 0).all()
            else:
                np.testing.assert_allclose(velocity, scale * reference)
            assert record.call_count == 4
    np.testing.assert_array_equal(state.time.numpy(), 0)


def test_concurrent_cpu_recording() -> None:
    """Force a warm caller to arrive inside another caller's native capture."""
    run = rotor().prepare(backend="warp", device="cpu", num_worlds=3, num_threads=1)
    params = run.parameters()
    state = run.state(params)
    solver = run.integrator(smx.SemiImplicitEuler(), dt=0.0001)
    recording, replay_requested = Event(), Event()
    submit = capture.run_sequence

    def pause(commands: list[Callable[[], None]]) -> None:
        """Hold the native recording open until the warm caller arrives.

        Args:
            commands: Prepared launches for one CPU graph.

        Returns:
            None. Submit all launches inside the capture.
        """
        recording.set()
        assert replay_requested.wait(timeout=10)
        submit(commands)

    def enter(*, record: bool) -> AbstractContextManager[None]:
        """Signal the replay request before waiting for the recorder.

        Args:
            record: Whether this caller needs a new graph.

        Returns:
            The original CPU scheduling scope.
        """
        if not record:
            replay_requested.set()
        return capture.cpu_rollout(record=record)

    def advance() -> tuple[Rollout, WarpStatus]:
        """Run three steps using the current caller's private buffers.

        Returns:
            The trajectory and device status.
        """
        return solver.rollout(params, state, duration=0.0003, errors="return")

    advance()
    with (
        ThreadPoolExecutor(1) as pool,
        patch.object(capture, "run_sequence", pause),
        patch.object(fixed, "cpu_rollout", enter),
    ):
        cold = pool.submit(advance)
        assert recording.wait(timeout=10)
        warm = advance()
        for result, status in (warm, cold.result(timeout=10)):
            status.raise_if_failed()
            np.testing.assert_allclose(result.times.numpy(), 0.0003)


def test_concurrent_cpu_replay() -> None:
    """Allow two warm callers to replay concurrently after recording."""
    together = Barrier(2, timeout=10)

    def replay() -> None:
        """Meet the other caller inside the shared replay scope."""
        with capture.cpu_rollout(record=False):
            together.wait()

    with ThreadPoolExecutor(2) as pool:
        other = pool.submit(replay)
        replay()
        other.result()
