"""Native recursive dynamics."""

from collections.abc import Callable
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest
import warp as wp

from soromox import model as sm
from soromox.execution.warp.math.expressions import linear_algebra
from soromox.execution.warp.mechanics.expressions import assembly
from soromox.execution.warp.mechanics.inertia_solve import EffectiveInertiaFactors
from soromox.execution.warp.mechanics.workspace import runtime_workspace
from tests.cases.mechanisms import (
    filtered_flexor,
    mixed_tree,
    serial_model,
    uniform_rod,
)
from tests.execution.derivative_cases import check_forward_dynamics_derivatives
from tests.execution.mechanical_cases import ROD_DYNAMICS_CASES


@pytest.mark.parametrize("copy", [False, True])
def test_branch_factors(device: str, copy: bool) -> None:
    """Check retained loads and symmetric boundary inertias on an asymmetric fork.

    Args:
        device: Warp CPU or CUDA device.
        copy: Copy factors before overwriting the original workspace.
    """
    model = mixed_tree()
    run = model.prepare(
        backend="warp",
        device=device,
        num_worlds=7,
        dtype="float64",
        forward_dynamics_solver="recursive",
    )
    params = run.parameters()
    rng = np.random.default_rng(123)
    shape = (run.num_worlds, model.num_generalized_velocities)
    state = run.state(
        params,
        q=run.import_arrays(rng.normal(0, 0.2, shape)),
        v=run.import_arrays(rng.normal(0, 0.1, shape)),
    )
    workspace = runtime_workspace(run, "forward_dynamics")
    group = workspace.groups[model]
    factors = group.factors
    # A root has no coupling to a parent. Poison unused slots so an
    # accidental read cannot be hidden by zero-filled device memory.
    factors.inertia_coupling_columns.assign(np.full((*shape, 6), np.nan))
    actual = run.forward_dynamics(params, state, workspace=workspace)
    assert np.isfinite(actual.numpy()).all()
    parent = factors.elimination_blocks.numpy()[:, 2]
    boundary = factors.articulated_inertia.numpy()[:, parent >= 0]
    assert boundary.shape[1] == 2
    np.testing.assert_allclose(boundary, boundary.swapaxes(-1, -2), atol=0, rtol=0)
    saved = EffectiveInertiaFactors.from_workspace(group, copy=copy)
    if copy:
        run.forward_dynamics(params, run.state(params), workspace=workspace)
    loads = rng.normal(size=(run.num_worlds, 5, shape[1]))
    solution = wp.empty(loads.shape, dtype=wp.float64, device=device)
    saved.solve_generalized_loads(
        run.import_arrays(loads), solution, max_concurrent_loads=2
    )
    inertia = run.inertia_matrix(params, state).numpy()
    np.testing.assert_allclose(solution.numpy() @ inertia, loads, rtol=1e-9, atol=1e-9)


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


@pytest.mark.parametrize(
    "joint",
    [
        sm.JointSpec.fixed(),
        sm.JointSpec.free(),
        sm.JointSpec.planar(),
        sm.JointSpec.prismatic("slide", axis=(0, 1, 0)),
    ],
)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_translated_mechanism(device: str, joint: sm.JointSpec, dtype: str) -> None:
    """Compare a distant tree with dense dynamics near the world origin.

    Args:
        device: Warp CPU or CUDA device.
        joint: World mount for the tree.
        dtype: Public storage type.
    """
    beam = uniform_rod("beam", 0.2)
    branch = uniform_rod("side", 0.1)
    payload = sm.InertiaSpec(
        "plate",
        beam.frame(s=0.09),
        mass=0.035,
        com=(0.01, 0.02, 0),
        inertia_com=sm.diagonal_inertia(1e-5, 2e-5, 2e-5),
    )
    results = []
    for distance, solver in ((0.0, "dense"), (0.0, "recursive"), (1000.0, "recursive")):
        mount = sm.Transform(xyz=(distance, -distance, distance), rpy=(0.0, 0.0, 0.4))
        root = replace(joint, parent_xform=mount)
        spec = (
            sm.ModelSpec(beam, root_joint=root)
            .attach(
                branch,
                parent=beam.frame(s=0.1),
                joint=sm.JointSpec.revolute("hinge", axis=(0, 0, 1)),
            )
            .with_inertias(payload)
        )
        model = spec.build(
            spatial_discretization={
                beam: sm.GVS.legendre(order=5, quadrature=sm.GaussLegendre(points=7)),
                branch: sm.GVS.legendre(order=0, strain_components=("kappa_z",)),
            }
        )
        run = model.prepare(
            backend="warp",
            device=device,
            dtype=dtype,
            num_worlds=2,
            forward_dynamics_solver=solver,
        )
        params = run.parameters()
        state = run.state(params)
        q = state.q.numpy().copy()
        if joint.kind == "free":
            q[:, 4:7] = distance
        elif joint.kind == "planar":
            q[:, 1:3] = distance
        elif joint.kind == "prismatic":
            q[:, 0] = distance
        # Replay exactly the same motion and load on all three models.
        rng = np.random.default_rng(39)
        v = rng.normal(0, 0.05, state.v.shape).astype(dtype)
        load = rng.normal(0, 0.001, state.v.shape).astype(dtype)
        state.q.assign(q)
        state.v.assign(v)
        effort = run.import_arrays(load)
        results.append(
            run.forward_dynamics(params, state, external_force=effort).numpy().copy()
        )
        pose = run.forward_kinematics(params, state, beam.base).numpy()
        shift = {
            "fixed": (0, 0, 0),
            "free": (1, 1, 1),
            "planar": (1, 1, 0),
            "prismatic": (0, 1, 0),
        }[joint.kind]
        expected = np.array(mount.xyz) + distance * (np.asarray(mount.rotation) @ shift)
        np.testing.assert_allclose(pose[0, :3, 3], expected, atol=1e-10)
    np.testing.assert_allclose(results[1], results[0], rtol=2e-6, atol=1e-5)
    np.testing.assert_array_equal(results[2], results[1])


@pytest.mark.parametrize("mode", ["mixed", "autodiff"])
def test_translated_derivatives(device: str, mode: str) -> None:
    """Compare translated dynamics products with the dense residual.

    Args:
        device: Warp CPU or CUDA device.
        mode: Implicit differentiation or explicit differentiation of elimination.
    """
    root = sm.JointSpec.free(
        parent_xform=sm.Transform(xyz=(100.0, -50.0, 30.0), rpy=(0.0, 0.2, 0.0))
    )
    model = sm.ModelSpec(uniform_rod("rod", 0.2), root_joint=root).build(
        spatial_discretization=sm.GVS.legendre(order=1, strain_components=("kappa_z",))
    )
    run = model.prepare(
        backend="warp",
        device=device,
        num_worlds=2,
        dtype="float64",
        forward_dynamics_solver="recursive",
    )
    check_forward_dynamics_derivatives(run, lambda x: x.numpy(), derivative_mode=mode)


@pytest.mark.parametrize("plane, width", [("xy", 3), (None, 6)])
def test_boundary_factors(device: str, plane: str | None, width: int) -> None:
    """Check retained response loads across a deformable block entrance.

    Args:
        device: Warp device alias.
        plane: Local strain plane or full spatial representation.
        width: Number of parent motion components.
    """
    links = [
        sm.LinkSpec(
            name,
            length=0.2,
            density=1000.0,
            cross_section=sm.CrossSection.circular(radius=0.01),
            material=sm.IsotropicMaterial(1e6, 0.3),
            reference_strain=(0, 0, 0, 1, 0, 0),
            strain_plane=plane,
        )
        for name in ("first", "second")
    ]
    model = (
        sm.ModelSpec(links[0])
        .attach(links[1], parent=links[0].tip)
        .build(
            spatial_discretization=sm.GVS.legendre(
                order=1, strain_components=("kappa_z", "sigma_y")
            )
        )
    )
    run = model.prepare(
        backend="warp",
        device=device,
        num_worlds=3,
        dtype="float64",
        forward_dynamics_solver="recursive",
    )
    params = run.parameters()
    state = run.state(params)
    workspace = runtime_workspace(run, "forward_dynamics")
    run.forward_dynamics(params, state, workspace=workspace)
    group = workspace.groups[model]
    assert group.factors.articulated_inertia.numpy().shape[-2:] == (width, width)
    if group.cuda_recursive_stages is not None:
        sites = group.cuda_recursive_stages.projected_sites
        assert sites.momentum.numpy().shape[-1] == width
    saved = EffectiveInertiaFactors.from_workspace(group, copy=True)
    loads = np.random.default_rng(12).normal(
        size=(3, 2, model.num_generalized_velocities)
    )
    result = wp.empty(loads.shape, dtype=wp.float64, device=device)
    saved.solve_generalized_loads(run.import_arrays(loads), result)
    inertia = run.inertia_matrix(params, state).numpy()
    np.testing.assert_allclose(result.numpy() @ inertia, loads, atol=1e-8, rtol=1e-8)
