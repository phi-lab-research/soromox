"""Native mechanics on the CPU and each available GPU."""

import numpy as np
import pytest
import warp as wp

from soromox import ModelRuntime
from soromox import model as sm
from soromox.execution.warp import api
from tests.cases.mechanisms import compliant_arm, filtered_flexor
from tests.execution.mechanical_cases import check_arm, check_rod, check_singular


@pytest.fixture(params=["cpu", "cuda:0"])
def device(request):
    """Use a native Warp device."""
    if request.param != "cpu" and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    return request.param


@pytest.mark.parametrize("case", [check_arm, check_rod, check_singular])
def test_mechanical_reference(device, case):
    """Compare native computations with independent equations."""
    case(
        lambda model: model.prepare(
            backend="warp", device=device, dtype="float64", num_worlds=2
        ),
        lambda x: wp.array(x, dtype=wp.float64, device=device),
        lambda x: x.numpy(),
    )


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_buffers_and_refresh(device, dtype):
    """Retain the original output and refresh parameters after an edit."""
    model = compliant_arm().build()
    run = model.prepare(backend="warp", device=device, dtype=dtype)
    params = run.parameters()
    x = run.state(params)
    op = "forward_dynamics"
    workspace = api.allocate_workspace(run, op)
    dest = api.allocate_output(run, op)
    ptr = dest.ptr
    status = run.status()

    def compute():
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
        run.inertia(params, x, workspace=workspace)


def test_interleaved_mechanics(device):
    """Restore global diagnostics from two model groups with different widths."""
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
