"""Native floating base motion."""

import numpy as np
import warp as wp

import soromox as smx
from soromox import model as sm
from tests.execution.base_cases import check_base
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
