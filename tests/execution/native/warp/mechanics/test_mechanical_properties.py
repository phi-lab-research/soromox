"""Reuse material operators only during their physical validity interval."""

import numpy as np
import pytest
import warp as wp

from soromox import LinearlyImplicitEuler
from tests.cases.mechanisms import bending_rod


@pytest.mark.parametrize("solver", ["dense", "recursive"])
def test_material_refresh(device: str, solver: str) -> None:
    """Detect changes through the same physical array during graph replay.

    Args:
        device: CPU or CUDA device under test.
        solver: Inertia factorization used by the implicit stage.
    """
    model = bending_rod(rolling=False, order=2)
    rod = model.spec.root
    runtime = model.prepare(
        backend="warp",
        device=device,
        num_worlds=2,
        dtype="float64",
        forward_dynamics_solver=solver,
    )
    modulus = wp.array([2e6, 2e6], dtype=wp.float64, device=device)
    params = runtime.parameters().at[rod].set(young_modulus=modulus)
    q = wp.array([[0.03, 0.02, -0.01]], dtype=wp.float64, device=device)
    state = runtime.state(params, q=q)
    method = LinearlyImplicitEuler()
    integrator = runtime.integrator(method, dt=0.0002)

    def run() -> tuple:
        """Advance the original state.

        Returns:
            Rollout and per-world diagnostics.
        """
        return integrator.rollout(params, state, duration=0.001, errors="return")

    initial, status = run()
    status.raise_if_failed()
    original = initial.continuation.state.v.numpy().copy()
    if device != "cpu":
        with wp.ScopedCapture(device=device) as capture:
            trajectory, status = run()
    for value in (4e6, 1e6, 2e6):
        params[rod].assign(
            young_modulus=wp.array([2e6, value], dtype=wp.float64, device=device)
        )
        if device == "cpu":
            trajectory, status = run()
        else:
            wp.capture_launch(capture.graph)
        status.raise_if_failed()
        actual = trajectory.continuation.state.v.numpy().copy()
        reference = runtime.integrator(method, dt=0.0002).rollout(
            params, state, duration=0.001
        )
        np.testing.assert_allclose(
            actual, reference.continuation.state.v.numpy(), rtol=1e-10, atol=1e-10
        )
        np.testing.assert_allclose(actual[0], original[0])
        if value != 2e6:
            assert not np.allclose(actual[1], original[1])
