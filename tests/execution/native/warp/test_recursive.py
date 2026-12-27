"""Native recursive dynamics."""

from collections.abc import Callable
from unittest.mock import patch

import numpy as np
import pytest

from soromox import model as sm
from soromox.execution.warp.derivatives import forward_dynamics, mechanics
from tests.cases.mechanisms import filtered_flexor, serial_model
from tests.execution.recursive_dynamics_cases import (
    check_forward_dynamics_derivatives,
    check_recursive_dynamics,
    check_rod_dynamics,
    floating_rod_with_payload,
)


def test_recursive_dynamics(device: str) -> None:
    """Exercise Warp recursive dynamics.

    Args:
        device: Execution device.
    """
    check_recursive_dynamics("warp", device, lambda x: x.numpy())


@pytest.mark.parametrize("case", [serial_model, floating_rod_with_payload])
def test_rod(device: str, case: Callable) -> None:
    """Check local factors and inertia projection on both Warp devices.

    Args:
        device: Warp device alias.
        case: Mixed or floating model factory.
    """
    check_rod_dynamics(case(), "warp", device, lambda x: x.numpy())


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


@pytest.mark.parametrize("case", [serial_model, floating_rod_with_payload])
def test_implicit(device: str, case: Callable) -> None:
    """Validate derivatives of the recursive solution without dense recording.

    Args:
        device: Warp execution device.
        case: Serial or floating rod factory.
    """
    with (
        patch.object(mechanics, "_terms", side_effect=AssertionError),
        patch.object(
            forward_dynamics, "record_linear_solve", side_effect=AssertionError
        ),
    ):
        check_forward_dynamics_derivatives(case(), "warp", device, lambda x: x.numpy())


@pytest.mark.parametrize("mode", ["mixed", "autodiff"])
def test_rod_motion_derivatives(device: str, mode: str) -> None:
    """Check shared SE(3) weights for coupled twist, bending and shear.

    Args:
        device: Warp execution device.
        mode: Implicit differentiation or explicit elimination.
    """
    model = (
        filtered_flexor()
        .with_actuators()
        .build(
            spatial_discretization=sm.GVS.legendre(
                order=1, cells=2, strain_components=("kappa_x", "kappa_z", "sigma_y")
            )
        )
    )
    check_forward_dynamics_derivatives(
        model, "warp", device, lambda x: x.numpy(), derivative_mode=mode
    )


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
            assert len(op._cache.program.boundaries) == 1
            sizes.append(op._cache.program.rows.shape[0])
    assert sizes[2] - sizes[1] <= 2.1 * (sizes[1] - sizes[0])


@pytest.mark.parametrize("name", ["inertia_product", "inverse_dynamics"])
def test_effort_actions(name: str, device: str) -> None:
    """Check both acceleration products without recording a dense matrix.

    Args:
        name: Required or inertial effort query.
        device: Execution device.
    """
    model = serial_model()
    run = model.prepare(backend="warp", num_worlds=2, dtype="float64", device=device)
    p = run.parameters()
    x = run.state(p)
    rng = np.random.default_rng(9)
    seed = run.import_arrays(rng.normal(size=(2, model.num_generalized_velocities)))
    expected = run.inertia_product(p, x, seed).numpy()
    op = run.query(name, wrt=("acceleration",))
    with (
        patch.object(mechanics, "_terms", side_effect=AssertionError),
        op.linearize(p, x, seed)[1] as record,
    ):
        np.testing.assert_allclose(
            record.jvp(acceleration=seed).numpy(), expected, atol=1e-10
        )
        np.testing.assert_allclose(
            record.vjp(seed).acceleration.numpy(), expected, atol=1e-10
        )


@pytest.mark.parametrize("mode", ["mixed", "autodiff"])
def test_root_translation(mode: str) -> None:
    """Keep the free root translation out of the mechanical residual.

    Args:
        mode: Implicit or explicit differentiation of the block solve.
    """
    model = floating_rod_with_payload()
    run = model.prepare(
        backend="warp",
        device="cpu",
        num_worlds=1,
        dtype="float64",
        forward_dynamics_solver="recursive",
    )
    p = run.parameters()
    rng = np.random.default_rng(7)
    delta = run.import_arrays(
        rng.normal(0, 0.02, (1, model.num_generalized_velocities))
    )
    x = run.state(p, q=run.retract_configuration(run.state(p).q, delta), v=delta)
    op = run.query("forward_dynamics", wrt=("state",), derivative_mode=mode)
    with op.linearize(p, x, external_force=delta)[1] as record:
        gradient = record.vjp(delta).state
        np.testing.assert_array_equal(gradient.q.numpy()[:, 4:7], 0.0)
        np.testing.assert_array_equal(gradient.v.numpy()[:, 3:6], 0.0)
