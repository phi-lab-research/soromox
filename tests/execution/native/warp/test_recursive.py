"""Native recursive dynamics."""

from collections.abc import Callable

import numpy as np
import pytest

from tests.cases.mechanisms import serial_model
from tests.execution.recursive_cases import check_recursion, check_rod, moving_rod


def test_recursion(device: str) -> None:
    """Exercise Warp recursive dynamics.

    Args:
        device: Execution device.
    """
    check_recursion("warp", device, lambda x: x.numpy())


@pytest.mark.parametrize("case", [serial_model, moving_rod])
def test_rod(device: str, case: Callable) -> None:
    """Check local factors and inertia projection on both Warp devices.

    Args:
        device: Warp device alias.
        case: Mixed or floating model factory.
    """
    check_rod(case(), "warp", device, lambda x: x.numpy())


def test_saved_rod_factors(device: str) -> None:
    """Replay both directions after another solve with different geometry.

    Args:
        device: Device used for the private factor storage.
    """
    model = serial_model()
    runtime = model.prepare(
        backend="warp",
        device=device,
        dtype="float64",
        num_worlds=2,
        forward_dynamics_solver="recursive",
    )
    p = runtime.parameters()
    state = runtime.state(p)
    seed = runtime.import_arrays(
        np.random.default_rng(5).normal(size=(2, model.num_generalized_velocities))
    )
    op = runtime.query("forward_dynamics", wrt=("external_force",))
    _, first = op.linearize(p, state, external_force=seed)
    edited = p.at[model.spec.root].set(length=runtime.import_arrays(np.array([0.3])))
    _, second = op.linearize(edited, state, external_force=seed)
    for fields, record in ((p, first), (edited, second)):
        matrix = runtime.inertia_matrix(fields, state).numpy()
        expected = np.linalg.solve(matrix, seed.numpy()[..., None])[..., 0]
        with record:
            np.testing.assert_allclose(
                record.jvp(external_force=seed).numpy(), expected, rtol=1.0e-8
            )
            np.testing.assert_allclose(
                record.vjp(seed).external_force.numpy(), expected, rtol=1.0e-8
            )
