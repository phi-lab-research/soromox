"""Warp integration tests."""

from unittest.mock import patch

import warp as wp

import soromox as smx
from tests.execution.integration_cases import check_steps, rotor


def test_fixed_steps(device):
    """Check repeated launches and rollback.

    Args:
        device: CPU or CUDA.
    """
    run = rotor().prepare(backend="warp", device=device, num_worlds=2, dtype="float64")
    check_steps(
        run, lambda x: wp.array(x, dtype=wp.float64, device=device), lambda x: x.numpy()
    )


def test_stage_storage(device: str) -> None:
    """Check that a longer rollout reuses trial states and physical tables.

    Args:
        device: CPU or CUDA device.
    """
    runtime = rotor().prepare(backend="warp", device=device, num_worlds=2)
    solver = runtime.integrator(smx.RK4(), dt=0.0001)
    params = runtime.parameters()
    state = runtime.state(params)
    control = runtime.control(motor=wp.array([[1.0]], dtype=wp.float32, device=device))
    solver.rollout(params, state, control, duration=0.0001)
    counts = []
    for duration in (0.0001, 0.0008):
        with patch.object(wp, "empty_like", wraps=wp.empty_like) as allocations:
            result = solver.rollout(params, state, control, duration=duration)
        counts.append(allocations.call_count)
        assert result.continuation.state.v.numpy()[0, 0] > 0.0
    assert counts[0] == counts[1]
