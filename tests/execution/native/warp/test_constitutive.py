"""Native material profiles."""

from unittest.mock import patch

import numpy as np
import pytest

from soromox import ModelRuntime
from soromox import model as sm
from soromox.execution.status import OPERATION_IDS, StatusCode
from soromox.execution.warp import api
from soromox.execution.warp.derivatives import instructions
from tests.cases.mechanisms import compliant_arm, filtered_flexor
from tests.execution.constitutive_cases import (
    check_constitutive_terms,
    check_custom_modes,
    check_mixed_modes,
    check_passive_materials,
    check_sectional_laws,
    check_static_balance,
)


def test_constitutive_terms(device: str) -> None:
    """Exercise Warp strain, stiffness and energy queries.

    Args:
        device: Execution device.
    """
    check_constitutive_terms("warp", device, lambda x: x.numpy())


def test_direct_constitutive_terms(device: str) -> None:
    """Read changed joint fields without constructing a derivative recording.

    Args:
        device: Execution device.
    """
    model = compliant_arm().build()
    run = model.prepare(backend="warp", device=device, dtype="float64", num_worlds=2)
    params = run.parameters()
    shoulder = model.joint_layouts[0].joint
    state = run.state(params, q=run._ops.array(run, [[0.5, 0.0]]))
    with patch.object(instructions, "record", side_effect=AssertionError):
        original = run.stiffness_matrix(params, state)
        params = params.at[shoulder].set(
            stiffness=run._ops.array(run, [2.0, 4.0]),
            rest=run._ops.array(run, [0.25, -0.25]),
        )
        changed = run.stiffness_matrix(params, state)
        energy = run.elastic_energy(params, state)
        force = run.elastic_force(params, state)
    np.testing.assert_allclose(changed.numpy()[:, 0, 0], [2.0, 4.0])
    np.testing.assert_allclose(energy.numpy(), [0.0625, 1.125])
    np.testing.assert_allclose(force.numpy()[:, 0], [0.5, 3.0])
    assert original.numpy()[0, 0, 0] == original.numpy()[1, 0, 0]


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_mixed_mechanics_buffers(device: str, dtype: str) -> None:
    """Reuse caller buffers across interleaved groups and recover after a bad row.

    Args:
        device: Warp device alias.
        dtype: Precision used for each model.

    Returns:
        None. Verify local shapes, sampled strain, energy and global diagnostics.
    """
    spec = filtered_flexor()
    uniform, linear = (
        spec.build(
            spatial_discretization=sm.GVS.legendre(
                order=order, strain_components=("sigma_x",)
            )
        )
        for order in (0, 1)
    )
    run = ModelRuntime.from_models(
        [linear, uniform, linear], backend="warp", device=device, dtype=dtype
    )
    params = run.parameters()
    state = (
        run.state(params)
        .at[linear]
        .set(q=run._ops.array(run, [[0.1, 0.2], [0.2, 0.3]]))
    )
    state = state.at[uniform].set(q=run._ops.array(run, [[0.4]]))
    targets = {linear: spec.root.frame(fraction=[[0.0, 1.0]]), uniform: spec.root.tip}
    workspace = api.allocate_workspace(run, "strain", target=targets)
    out = api.allocate_output(run, "strain", target=targets)
    status = run.status()
    sample = run.query("strain")
    bad = state.at[linear].set(q=run._ops.array(run, [[0.1, 0.2], [np.nan, 0.3]]))
    result, diagnostics = sample(
        params,
        bad,
        targets,
        workspace=workspace,
        out=out,
        status=status,
        errors="return",
    )
    assert result is out and diagnostics is status
    np.testing.assert_array_equal(status.code.numpy(), [0, 0, StatusCode.INVALID_INPUT])
    assert status.operation.numpy()[2] == OPERATION_IDS["strain"]
    status.clear()
    run.strain(params, state, targets, workspace=workspace, out=out, status=status)
    assert out[uniform].shape == (1, 6)
    assert out[linear].shape == (2, 2, 6)
    np.testing.assert_allclose(out[uniform].numpy()[:, 3], [1.4], rtol=1e-6)
    np.testing.assert_allclose(
        out[linear].numpy()[:, :, 3], [[0.9, 1.3], [0.9, 1.5]], rtol=1e-6
    )
    with pytest.raises(ValueError, match="Workspace"):
        run.strain(params, state, spec.root.tip, workspace=workspace)

    values = {}
    for name in ("stiffness_matrix", "elastic_force", "elastic_energy"):
        work = api.allocate_workspace(run, name)
        dest = api.allocate_output(run, name)
        operation = run.query(name)
        assert operation(params, state, workspace=work, out=dest, status=status) is dest
        values[name] = dest
    for model, num_worlds, num_dofs in ((linear, 2, 2), (uniform, 1, 1)):
        stiffness = values["stiffness_matrix"][model].numpy()
        force = values["elastic_force"][model].numpy()
        energy = values["elastic_energy"][model].numpy()
        assert stiffness.shape == (num_worlds, num_dofs, num_dofs)
        assert force.shape == (num_worlds, num_dofs)
        assert energy.shape == (num_worlds,)
        q = state[model].q.numpy()
        np.testing.assert_allclose(
            np.einsum("wij,wj->wi", stiffness, q), force, rtol=1e-5
        )
        np.testing.assert_allclose(0.5 * np.sum(q * force, axis=1), energy, rtol=1e-5)
    _, diagnostics = run.elastic_energy(params, bad, errors="return")
    np.testing.assert_array_equal(
        diagnostics.code.numpy(), [0, 0, StatusCode.INVALID_INPUT]
    )
    assert diagnostics.operation.numpy()[2] == OPERATION_IDS["elastic_energy"]


def test_static_balance(device: str) -> None:
    """Check user modes and static compensation on Warp.

    Args:
        device: Execution device.
    """
    check_static_balance("warp", device, lambda x: x.numpy())


def test_custom_modes(device: str) -> None:
    """Integrate an axial cosine mode on Warp.

    Args:
        device: Native Warp device.
    """
    check_custom_modes("warp", device, lambda value: value.numpy())


def test_mixed_modes(device: str) -> None:
    """Check mixed strain families and length derivatives on Warp.

    Args:
        device: Execution device.
    """
    check_mixed_modes("warp", device, lambda value: value.numpy())


def test_sectional_laws(device: str) -> None:
    """Check geometric and calibrated rod stiffness on Warp.

    Args:
        device: CPU or CUDA device.
    """
    check_sectional_laws("warp", device, lambda x: x.numpy())


def test_passive_materials(device: str) -> None:
    """Check material effort, energy and implicit dynamics on Warp.

    Args:
        device: CPU or CUDA device.
    """
    check_passive_materials("warp", device, lambda x: x.numpy())


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_mixed_materials(device: str, dtype: str) -> None:
    """Keep prescribed and isotropic materials distinct across interleaved models.

    Args:
        device: CPU or CUDA device.
        dtype: Precision for both models.
    """
    section = sm.CrossSection.circular(radius=0.01)
    spatial = sm.GVS.legendre(order=0, strain_components=("sigma_x",))
    models = []
    for material in (
        sm.SectionalLinearMaterial(np.eye(6), 2 * np.eye(6)),
        sm.IsotropicMaterial(1.0e6, 0.3, viscosity=20.0),
    ):
        link = sm.LinkSpec(
            "tube", length=0.2, density=1000.0, cross_section=section, material=material
        )
        models.append(sm.ModelSpec(link).build(spatial_discretization=spatial))
    a, b = models
    run = ModelRuntime.from_models(
        [a, b, a], backend="warp", device=device, dtype=dtype
    )
    params = run.parameters()
    state = run.state(params)
    result = run.damping_matrix(params, state)
    np.testing.assert_allclose(result[a].numpy(), 0.4, rtol=1e-6)
    np.testing.assert_allclose(result[b].numpy(), 0.2 * 60 * np.pi * 1.0e-4, rtol=1e-6)
    invalid = params.at[a][a.spec.root].set(
        damping=run.import_arrays(np.stack((np.eye(6), -np.eye(6))).astype(dtype))
    )
    _, status = run.damping_matrix(invalid, state, errors="return")
    np.testing.assert_array_equal(status.code.numpy(), [0, 0, StatusCode.INVALID_INPUT])
