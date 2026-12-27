"""Native planar motion."""

import numpy as np
import pytest
import warp as wp

from soromox import model as sm
from soromox.execution import NumericalError
from soromox.execution.warp import api
from tests.execution.planar_cases import check_planar


def test_planar(device: str) -> None:
    """Compare local planar and spatial motion on the selected Warp device.

    Args:
        device: Execution device.
    """
    check_planar("warp", device, lambda x: x.numpy())


@pytest.mark.parametrize("rolling", [False, True])
def test_planar_forward_dynamics(device: str, rolling: bool) -> None:
    """Check projected and transported rod accelerations and invalid strain.

    Args:
        device: Warp device alias.
        rolling: Mount on a rotating base when true.
    """
    link = sm.LinkSpec(
        "bend",
        length=0.15,
        density=1000.0,
        material=sm.IsotropicMaterial(2e6, 0.45),
        cross_section=sm.CrossSection.circular(radius=0.01),
        strain_plane="xy",
    )
    joint = (
        sm.JointSpec.revolute("roll", axis=(1, 0, 0))
        if rolling
        else sm.JointSpec.fixed()
    )
    model = sm.ModelSpec(link, root_joint=joint).build(
        spatial_discretization=sm.GVS.legendre(order=1, strain_components=("kappa_z",))
    )
    run = model.prepare(backend="warp", device=device, dtype="float64")
    params = run.parameters()
    work = api.allocate_workspace(run, "forward_dynamics")
    assert (work.groups[model].stages is not None) == run.device.is_cuda
    q = wp.full(
        (1, model.num_generalized_coordinates), 0.2, dtype=wp.float64, device=device
    )
    state = run.state(params, q=q, v=wp.clone(q))
    terms = run.dynamics_terms(params, state)
    bias = (
        terms.gravity_force.numpy()
        + terms.coriolis_force.numpy()
        + terms.passive_force.numpy()
    )
    expected = np.linalg.solve(terms.inertia_matrix.numpy()[0], -bias[0])
    actual = run.forward_dynamics(params, state, workspace=work)
    np.testing.assert_allclose(actual.numpy()[0], expected, rtol=1e-9, atol=1e-10)
    invalid = params.at[link].set(
        reference_strain=wp.array(
            [[0.1, 0, 0, 1, 0, 0]], dtype=wp.float64, device=device
        )
    )
    with pytest.raises(NumericalError):
        run.forward_dynamics(invalid, state, workspace=work)
