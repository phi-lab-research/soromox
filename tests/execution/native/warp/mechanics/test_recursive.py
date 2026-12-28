"""Native recursive dynamics."""

from collections.abc import Callable
from unittest.mock import patch

import numpy as np
import pytest

from soromox import model as sm
from soromox.execution.warp.math.expressions import linear_algebra
from soromox.execution.warp.mechanics.expressions import assembly
from tests.cases.mechanisms import (
    filtered_flexor,
    serial_model,
)
from tests.execution.derivative_cases import check_forward_dynamics_derivatives
from tests.execution.mechanical_cases import ROD_DYNAMICS_CASES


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


@pytest.mark.parametrize("case", ROD_DYNAMICS_CASES)
def test_implicit(device: str, case: Callable) -> None:
    """Validate derivatives of the recursive solution without dense recording.

    Args:
        device: Warp execution device.
        case: Serial rod model factory.
    """
    with (
        patch.object(assembly, "assemble", side_effect=AssertionError),
        patch.object(linear_algebra, "record_linear_solve", side_effect=AssertionError),
    ):
        run = case().prepare(
            backend="warp",
            device=device,
            num_worlds=2,
            dtype="float64",
            forward_dynamics_solver="recursive",
        )
        check_forward_dynamics_derivatives(run, lambda x: x.numpy())


def test_recording_size() -> None:
    """Bound the scalar work per cell as the chain grows."""
    sizes = []
    for cells in (2, 4, 8):
        model = (
            filtered_flexor()
            .with_actuators()
            .build(
                spatial_discretization=sm.GVS.legendre(
                    order=1, cells=cells, strain_components=("kappa_z",)
                )
            )
        )
        run = model.prepare(
            backend="warp",
            device="cpu",
            dtype="float64",
            num_worlds=1,
            forward_dynamics_solver="recursive",
        )
        p = run.parameters()
        op = run.query("forward_dynamics", wrt=("state",))
        with op.linearize(p, run.state(p))[1]:
            assert len(op._cache.instructions.boundaries) == 1
            sizes.append(op._cache.instructions.rows.shape[0])
    assert sizes[2] - sizes[1] <= 2.1 * (sizes[1] - sizes[0])
