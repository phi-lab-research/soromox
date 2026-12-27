"""Native constant strain."""

import numpy as np
import pytest

from soromox import model as sm
from soromox.execution.warp import api
from tests.execution.constant_cases import check_constant, rod


def test_constant(device: str) -> None:
    """Exercise Warp constant strain.

    Args:
        device: Execution device.
    """
    check_constant("warp", device, lambda x: x.numpy())


def test_cache_refresh(device: str) -> None:
    """Reuse the composite inertia until a physical field changes.

    Args:
        device: Target device.
    """
    link = rod("beam", 0.2)
    model = sm.ModelSpec(
        link, root_joint=sm.JointSpec.revolute("roll", axis=(0, 0, 1))
    ).build(spatial_discretization=sm.GVS.rigid())
    run = model.prepare(backend="warp", device=device, dtype="float64")
    params = run.parameters()
    state = run.state(params)
    work = api.allocate_workspace(run, "inertia_matrix")
    for length in (0.2, 0.2, 0.4, 0.2):
        params[link].length.fill_(length)
        value = run.inertia_matrix(params, state, workspace=work)
        np.testing.assert_allclose(
            value.numpy(),
            1000 * np.pi * 0.01**2 * length * (length**2 / 3 + 0.01**2 / 4),
            rtol=1.0e-10,
        )


@pytest.mark.parametrize("solver", ["dense", "recursive"])
def test_mixed_rigid_cache(device: str, solver: str) -> None:
    """Refresh a rigid rod attached to a variable strain link on repeated solves.

    Args:
        device: Warp device alias.
        solver: Forward method using the updated aggregate.
    """
    beam, tool = rod("beam", 0.2), rod("tool", 0.1)
    model = (
        sm.ModelSpec(beam)
        .attach(tool, parent=beam.tip)
        .build(
            spatial_discretization={
                beam: sm.GVS.legendre(order=1, strain_components=("kappa_y",)),
                tool: sm.GVS.rigid(),
            }
        )
    )
    run = model.prepare(
        backend="warp", device=device, dtype="float64", forward_dynamics_solver=solver
    )
    params = run.parameters()
    state = run.state(params)
    work = api.allocate_workspace(run, "forward_dynamics")
    assert work.groups[model].stages is None
    for length in (0.1, 0.25, 0.1):
        params[tool].length.fill_(length)
        terms = run.dynamics_terms(params, state)
        expected = np.linalg.solve(
            terms.inertia_matrix.numpy()[0], -terms.gravity_force.numpy()[0]
        )
        actual = run.forward_dynamics(params, state, workspace=work)
        np.testing.assert_allclose(actual.numpy()[0], expected, rtol=1e-10)
