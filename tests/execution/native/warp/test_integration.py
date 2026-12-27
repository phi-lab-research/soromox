"""Warp integration tests."""

import warp as wp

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
