"""Constraint equations in Warp."""

import pytest

from tests.execution.constraint_cases import check_constraints


@pytest.mark.parametrize("solver", ["dense", "recursive"])
def test_constraints(device: str, solver: str) -> None:
    """Check both retained mechanical responses.

    Args:
        device: CPU or CUDA device.
        solver: Inertia algorithm.
    """
    check_constraints(
        lambda m: m.prepare(
            backend="warp",
            device=device,
            num_worlds=2,
            dtype="float64",
            forward_dynamics_solver=solver,
        ),
        lambda value: value.numpy(),
    )
