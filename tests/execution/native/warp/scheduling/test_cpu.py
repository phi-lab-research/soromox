"""Check independent CPU replay and the lifetime of partition workspaces."""

from unittest.mock import patch

import numpy as np
import pytest

import soromox as smx
from soromox import model as sm
from soromox.execution.warp.integration import fixed
from soromox.execution.warp.scheduling.cpu.partitions import world_ranges
from tests.cases.mechanisms import rotary_stage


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
        assert record.call_count == 3 * 3
        assert join.call_count == 1
        q[[2, 5], 1] = -0.5 * dt
        state.q.assign(q)
        hit = method.rollout(params, state, duration=5 * dt, save_at=[0, dt, 3 * dt])
        assert join.call_count == 2
        assert record.call_count == 9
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
        assert record.call_count == 9
