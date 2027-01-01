"""Native mechanics on the CPU and each available GPU."""

from collections.abc import Callable

import numpy as np
import pytest
import warp as wp

from soromox import ModelRuntime
from soromox import model as sm
from soromox.execution import UnsupportedQueryError
from soromox.execution.status import StatusCode
from soromox.execution.warp import api
from tests.cases.mechanisms import bending_rod, compliant_arm, filtered_flexor
from tests.execution.mechanical_cases import MECHANICAL_CASES
from tests.execution.native.forward_execution import check_forward_execution


@pytest.mark.parametrize("case,solver", MECHANICAL_CASES)
def test_mechanical_reference(device: str, case: Callable, solver: str) -> None:
    """Compare native computations with independent equations.

    Args:
        device: Warp device alias.
        case: Reference calculation shared by JAX and Warp.
        solver: Forward dynamics algorithm.
    """
    case(
        lambda model: model.prepare(
            backend="warp",
            device=device,
            dtype="float64",
            num_worlds=2,
            forward_dynamics_solver=solver,
        ),
        lambda x: wp.array(x, dtype=wp.float64, device=device),
        lambda x: x.numpy(),
    )


def test_interleaved_mechanics(device: str) -> None:
    """Restore global diagnostics from two model groups with different widths.

    Args:
        device: Warp device alias.
    """
    arm = compliant_arm().build()
    rod = filtered_flexor().build(spatial_discretization=sm.GVS.legendre(order=0))
    run = ModelRuntime.from_models([arm, rod, arm, rod], backend="warp", device=device)
    params = (
        run.parameters()
        .at[rod][rod.spec.root]
        .set(density=wp.array([0.0, 1050.0], dtype=wp.float32, device=device))
    )
    x = run.state(params)
    out = api.allocate_output(run, "forward_dynamics")
    value, status = run.forward_dynamics(params, x, out=out, errors="return")
    assert value is out
    assert out[rod].shape == (2, 6)
    assert out[arm].shape == (2, 2)
    np.testing.assert_array_equal(status.code.numpy(), [0, 2, 0, 0])
    assert np.isnan(value[rod].numpy()[0]).all()
    np.testing.assert_allclose(value[arm].numpy()[:, 1], 1.5696 / 0.052, rtol=1e-6)


def test_unsupported_workspace(device: str) -> None:
    """Reject queries without a mechanical buffer layout before allocation.

    Args:
        device: Warp device alias.

    Returns:
        None. Verify queries with their own result layouts fail explicitly.
    """
    run = compliant_arm().build().prepare(backend="warp", device=device)
    for name in ("cross_section_contours", "actuation_matrix"):
        run.query(name)
        with pytest.raises(UnsupportedQueryError, match=name):
            api.allocate_output(run, name)
        with pytest.raises(UnsupportedQueryError, match=name):
            api.allocate_workspace(run, name)


@pytest.mark.parametrize("solver", ["dense", "recursive"])
def test_forward_execution(
    device: str, monkeypatch: pytest.MonkeyPatch, solver: str
) -> None:
    """Guard standard mechanics, constraints and integration against AD.

    Args:
        device: CPU or CUDA device.
        monkeypatch: Temporary differentiation guards.
        solver: Forward dynamics solver.
    """
    check_forward_execution(monkeypatch, "warp", solver, device)


def test_force_output_overflow(device: str) -> None:
    """Reject a force outside single precision and mask the complete world.

    Args:
        device: Warp CPU or CUDA device.
    """
    run = bending_rod(rolling=True, order=1).prepare(
        backend="warp", device=device, dtype="float32", num_worlds=2
    )
    params = run.parameters()
    state = run.state(
        params,
        q=wp.full((2, 3), 0.2, dtype=wp.float32, device=device),
        v=wp.array([[1.0] * 3, [1e24] * 3], dtype=wp.float32, device=device),
    )
    for query in (run.dynamics_terms, run.coriolis_force):
        result, status = query(params, state, errors="return")
        np.testing.assert_array_equal(
            status.code.numpy(), [0, StatusCode.INVALID_INPUT]
        )
        fields = (
            (
                result.inertia_matrix,
                result.coriolis_force,
                result.passive_force,
                result.gravity_force,
            )
            if hasattr(result, "inertia_matrix")
            else (result,)
        )
        for field in fields:
            assert np.isfinite(field.numpy()[0]).all()
            assert np.isnan(field.numpy()[1]).all()
