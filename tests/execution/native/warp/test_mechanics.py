"""Native mechanics on the CPU and each available GPU."""

from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest
import warp as wp

from soromox import ModelRuntime
from soromox import model as sm
from soromox.execution.warp import api
from tests.cases.mechanisms import compliant_arm, filtered_flexor
from tests.execution.mechanical_cases import check_arm, check_rod, check_singular


@pytest.mark.parametrize("case", [check_arm, check_rod, check_singular])
def test_mechanical_reference(device: str, case: Callable) -> None:
    """Compare native computations with independent equations.

    Args:
        device: Warp device alias.
        case: Reference calculation shared by JAX and Warp.
    """
    case(
        lambda model: model.prepare(
            backend="warp", device=device, dtype="float64", num_worlds=2
        ),
        lambda x: wp.array(x, dtype=wp.float64, device=device),
        lambda x: x.numpy(),
    )


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_buffers_and_refresh(device: str, dtype: str) -> None:
    """Retain the original output and refresh parameters after an edit.

    Args:
        device: Warp device alias.
        dtype: Runtime precision.
    """
    model = compliant_arm().build()
    run = model.prepare(backend="warp", device=device, dtype=dtype)
    params = run.parameters()
    x = run.state(params)
    op = "forward_dynamics"
    workspace = api.allocate_workspace(run, op)
    dest = api.allocate_output(run, op)
    ptr = dest.ptr
    status = run.status()

    def compute() -> np.ndarray:
        """Run the same query into the caller's buffers.

        Returns:
            Independent host copy of the angular accelerations in rad/s².
        """
        result, diagnostics = run.forward_dynamics(
            params, x, out=dest, status=status, workspace=workspace, errors="return"
        )
        assert result is dest and dest.ptr == ptr and diagnostics is status
        diagnostics.raise_if_failed()
        return result.numpy().copy()

    before = compute()
    params[model.spec.links[-1]].assign(
        mass=wp.array([1.2], dtype=getattr(wp, dtype), device=device)
    )
    after = compute()
    assert after[0, 1] > before[0, 1]
    with pytest.raises(ValueError, match="independent"):
        run.forward_dynamics(params, x, out=x.q)
    shared = wp.zeros(3, dtype=getattr(wp, dtype), device=device)
    with pytest.raises(ValueError, match="independent"):
        run.forward_dynamics(
            params, x, tau=shared[:2].reshape((1, 2)), out=shared[1:].reshape((1, 2))
        )
    with pytest.raises(ValueError, match="Workspace"):
        run.inertia_matrix(params, x, workspace=workspace)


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


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_terms_storage(device: str, dtype: str) -> None:
    """Refresh the four caller-owned arrays and reject overlapping outputs.

    Args:
        device: Warp device alias.
        dtype: Requested runtime precision.
    """
    run = (
        compliant_arm()
        .build()
        .prepare(backend="warp", device=device, dtype=dtype, num_worlds=2)
    )
    params = run.parameters()
    state = run.state(params)
    work = api.allocate_workspace(run, "dynamics_terms")
    dest = api.allocate_output(run, "dynamics_terms")
    pointers = [
        dest.inertia_matrix.ptr,
        dest.coriolis_force.ptr,
        dest.gravity_force.ptr,
        dest.passive_force.ptr,
    ]
    for mass in (0.7, 0.9):
        params[run.models[0].spec.links[-1]].assign(
            mass=wp.array([mass], dtype=getattr(wp, dtype), device=device)
        )
        terms = run.dynamics_terms(params, state, out=dest, workspace=work)
        assert terms is dest
        assert pointers == [
            terms.inertia_matrix.ptr,
            terms.coriolis_force.ptr,
            terms.gravity_force.ptr,
            terms.passive_force.ptr,
        ]
        np.testing.assert_allclose(
            terms.gravity_force.numpy()[:, 1], -9.81 * mass * 0.2, rtol=1e-6
        )
    with pytest.raises(ValueError, match="independent"):
        run.dynamics_terms(
            params, state, out=replace(dest, gravity_force=dest.passive_force)
        )
    with pytest.raises(TypeError, match="container"):
        run.dynamics_terms(params, state, out=dest.inertia_matrix)
    with pytest.raises(ValueError, match="independent"):
        run.inverse_dynamics(params, state, state.v, out=state.v)


def test_mixed_inverse_dynamics(device: str) -> None:
    """Recover per-model accelerations and keep diagnostic rows in world order.

    Args:
        device: Warp device alias.
    """
    arm = compliant_arm().build()
    rod = filtered_flexor().build(spatial_discretization=sm.GVS.legendre(order=0))
    run = ModelRuntime.from_models(
        [arm, rod, arm, rod], backend="warp", device=device, dtype="float64"
    )
    params = run.parameters()
    state = run.state(params)
    desired = {
        arm: wp.array([[1.0, -1.0], [2.0, 0.5]], dtype=wp.float64, device=device),
        rod: wp.ones((1, 6), dtype=wp.float64, device=device),
    }
    dest = api.allocate_output(run, "inverse_dynamics")
    load = run.inverse_dynamics(params, state, desired, out=dest)
    assert load is dest
    result = run.forward_dynamics(params, state, tau=load)
    np.testing.assert_allclose(result[arm].numpy(), desired[arm].numpy(), atol=1e-10)
    np.testing.assert_allclose(result[rod].numpy(), np.ones((2, 6)), atol=1e-9)
    out = api.allocate_output(run, "dynamics_terms")
    terms = run.dynamics_terms(params, state, out=out)
    assert terms is out
    assert terms[arm].inertia_matrix.shape == (2, 2, 2)
    assert terms[rod].inertia_matrix.shape == (2, 6, 6)
    with pytest.raises(ValueError, match="each distinct model"):
        run.inverse_dynamics(params, state, {arm: desired[arm]})
    desired[arm] = wp.array(
        [[1.0, 0.0], [float("nan"), 0.0]], dtype=wp.float64, device=device
    )
    _, status = run.inverse_dynamics(params, state, desired, errors="return")
    np.testing.assert_array_equal(status.code.numpy(), [0, 0, 1, 0])
