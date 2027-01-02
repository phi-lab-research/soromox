"""Check staged Warp solves against the fused equations and launch contract."""

from unittest.mock import patch

import numpy as np
import pytest
import warp as wp

from soromox import ModelRuntime, SemiImplicitEuler
from soromox import model as sm
from soromox.execution import NumericalError
from soromox.execution.mechanics import layout
from soromox.execution.status import StatusCode
from soromox.execution.warp import api
from soromox.execution.warp.mechanics import kernels
from soromox.execution.warp.mechanics.assembly import DynamicsWorkspace
from soromox.execution.warp.mechanics.cuda import workspace
from soromox.execution.warp.mechanics.inertia_solve import EffectiveInertiaFactors
from soromox.execution.warp.mechanics.kernels.cuda import independent_blocks
from soromox.execution.warp.mechanics.kernels.cuda.dense_solve import (
    dense_threads_per_world,
)
from soromox.execution.warp.mechanics.kernels.cuda.motion import (
    compose_terminal_motion_cuda_kernel,
    evaluate_strain_columns_cuda_kernel,
)
from tests.cases.mechanisms import (
    bending_rod,
    filtered_flexor,
    floating_rod_with_payload,
    mixed_rod_tree,
    serial_model,
    uniform_rod,
)

_FORWARD = "forward_dynamics"
_STAGES = (
    kernels.evaluate_increments_cuda_kernel,
    evaluate_strain_columns_cuda_kernel,
    kernels.compose_motion_cuda_kernel,
    kernels.compose_motion_columns_cuda_kernel,
    compose_terminal_motion_cuda_kernel,
    kernels.project_sites_cuda_kernel,
    kernels.assemble_terms_cuda_kernel,
    kernels.solve_forward_dynamics_cuda_kernel,
)


def test_rod_eligibility() -> None:
    """Bind staged execution by motion and mass layout alone."""
    motion_traversal = layout.build_dynamics_layout(serial_model(), 1).motion_traversal
    assert workspace.use_cuda_projection(8, motion_traversal)
    assert not workspace.use_cuda_projection(0, motion_traversal)


@pytest.mark.parametrize("intervals", [1, 4])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_staged_solve(device: str, intervals: int, dtype: str) -> None:
    """Compare mixed motion, scratch reuse and stage count under refinement.

    Args:
        device: Warp device alias.
        intervals: Subdivisions of the Legendre link.
        dtype: Storage precision.
    """
    model = serial_model(intervals)
    run = model.prepare(backend="warp", device=device, num_worlds=7, dtype=dtype)
    work = api.allocate_workspace(run, _FORWARD)
    stages = work.groups[model].cuda_dense_stages
    if not run.device.is_cuda:
        assert stages is None
        return
    assert stages is not None
    inertia = (
        api.allocate_workspace(run, "inertia_matrix").groups[model].cuda_dense_stages
    )
    assert inertia.sites.site_ranges.ptr == stages.sites.site_ranges.ptr
    assert inertia.sites.loads.ptr != stages.sites.loads.ptr
    fused = api.allocate_workspace(run, _FORWARD, fused=True)
    params = run.parameters()
    rng = np.random.default_rng(51)
    values = rng.normal(size=(7, model.num_generalized_velocities)).astype(dtype)
    initial = run.state(
        params,
        q=wp.array(values * 0.1, device=device),
        v=wp.array(values, device=device),
    )
    out = api.allocate_output(run, _FORWARD)
    status = run.status()
    for scale in (0.2, -0.3):
        force = wp.array(values * scale, device=device)
        reference = run.forward_dynamics(
            params, initial, external_force=force, workspace=fused
        )
        with patch.object(wp, "launch", wraps=wp.launch) as launches:
            run.forward_dynamics(
                params,
                initial,
                external_force=force,
                workspace=work,
                out=out,
                status=status,
            )
        selected = [c for c in launches.call_args_list if c.args[0] in _STAGES]
        assert tuple(c.args[0] for c in selected) == _STAGES
        assert all(c.kwargs["block_dim"] == 32 for c in selected)
        assert work.groups[model].cuda_dense_stages is stages
        np.testing.assert_allclose(
            out.numpy(), reference.numpy(), rtol=1e-9, atol=1e-10
        )


@pytest.mark.parametrize(
    "joint", [sm.JointSpec.fixed(), sm.JointSpec.planar(), sm.JointSpec.free()]
)
@pytest.mark.parametrize("solver", ["dense", "recursive"])
def test_replay(device: str, joint: sm.JointSpec, solver: str) -> None:
    """Replay changed inputs, an invalid row and recovery on the same stream.

    Args:
        device: Warp device alias.
        joint: Incoming joint of a rod with spatial bending and torsion.
        solver: Runtime forward dynamics method.
    """
    if device == "cpu":
        pytest.skip("CUDA graph replay requires CUDA")
    spec = sm.ModelSpec(filtered_flexor().root, root_joint=joint)
    model = spec.build(
        spatial_discretization=sm.GVS.legendre(
            order=2, strain_components=("kappa_x", "kappa_y", "kappa_z")
        )
    )
    run = model.prepare(
        backend="warp",
        device=device,
        num_worlds=3,
        dtype="float64",
        forward_dynamics_solver=solver,
    )
    params = run.parameters()
    rates = np.random.default_rng(52).normal(size=(3, model.num_generalized_velocities))
    velocity = wp.array(rates, dtype=wp.float64, device=device)
    q = run.retract_configuration(run.state(params).q, velocity)
    state = run.state(params, q=q, v=velocity)
    work = api.allocate_workspace(run, _FORWARD)
    assert (work.groups[model].cuda_dense_stages is not None) == (solver == "dense")
    if solver == "recursive":
        with pytest.raises(ValueError, match="dense"):
            api.allocate_workspace(run, _FORWARD, fused=True)
    reference = model.prepare(
        backend="warp", device=device, num_worlds=3, dtype="float64"
    )
    dense_params = reference.parameters()
    fused = api.allocate_workspace(reference, _FORWARD, fused=True)
    out = api.allocate_output(run, _FORWARD)
    status = run.status()

    def evaluate() -> None:
        """Record a reset and one forward solve using caller storage."""
        status.clear()
        run.forward_dynamics(
            params, state, workspace=work, out=out, status=status, errors="return"
        )

    evaluate()
    with wp.ScopedCapture(device=device) as capture:
        evaluate()
    for value in (0.3, np.nan, -0.1):
        rates[1, -1] = value
        state.v.assign(rates)
        expected, diagnostic = reference.forward_dynamics(
            dense_params,
            reference.state(dense_params, q=state.q, v=state.v),
            workspace=fused,
            errors="return",
        )
        wp.capture_launch(capture.graph)
        code = StatusCode.INVALID_INPUT if np.isnan(value) else 0
        np.testing.assert_array_equal(status.code.numpy(), [0, code, 0])
        np.testing.assert_array_equal(status.code.numpy(), diagnostic.code.numpy())
        # Compare replay with a fresh evaluation separately from the
        # independent dense factorization of the floating system.
        fresh, _ = run.forward_dynamics(params, state, errors="return")
        np.testing.assert_array_equal(out.numpy(), fresh.numpy())
        np.testing.assert_allclose(
            out.numpy(),
            expected.numpy(),
            rtol=5e-9 if solver == "recursive" else 1e-9,
            atol=1e-10,
            equal_nan=True,
        )


@pytest.mark.parametrize("solver", ["dense", "recursive"])
def test_rod_products_and_failures(device: str, solver: str) -> None:
    """Compare force products to the inertia solve and isolate invalid sites.

    Args:
        device: Warp device alias.
        solver: Runtime forward dynamics method.
    """
    model = filtered_flexor().build(
        spatial_discretization=sm.GVS.legendre(order=1, strain_components=("kappa_z",))
    )
    run = model.prepare(
        backend="warp",
        device=device,
        num_worlds=3,
        dtype="float64",
        forward_dynamics_solver=solver,
    )
    params = run.parameters()
    force = wp.array([[0.1, -0.2]], dtype=wp.float64, device=device)
    state = run.state(params, q=force)
    op = run.query(_FORWARD, wrt=("external_force",))
    value, record = op.linearize(params, state, external_force=force)
    with record:
        direction = record.jvp(external_force=force)
        gradient = record.vjp(value).external_force
    inertia = run.inertia_matrix(params, state).numpy()
    expected = np.linalg.solve(inertia, value.numpy()[..., None])[..., 0]
    np.testing.assert_allclose(gradient.numpy(), expected.sum(axis=0, keepdims=True))
    np.testing.assert_allclose(
        (inertia @ direction.numpy()[..., None])[..., 0],
        np.repeat(force.numpy(), 3, axis=0),
    )
    density = wp.array([1000.0, 0.0, -1.0], dtype=wp.float64, device=device)
    edited = params.at[model.spec.root].set(density=density)
    work = api.allocate_workspace(run, _FORWARD)
    failed, status = run.forward_dynamics(
        edited, state, workspace=work, errors="return"
    )
    np.testing.assert_array_equal(
        status.code.numpy(), [0, StatusCode.SINGULAR, StatusCode.INVALID_INPUT]
    )
    assert np.isfinite(failed.numpy()[0]).all()
    assert np.isnan(failed.numpy()[1:]).all()
    recovered = run.forward_dynamics(
        params, state, external_force=force, workspace=work
    )
    np.testing.assert_allclose(recovered.numpy(), value.numpy())


@pytest.mark.parametrize("rolling", [False, True])
@pytest.mark.parametrize("solver", ["dense", "recursive"])
def test_planar_forward_dynamics(device: str, rolling: bool, solver: str) -> None:
    """Check projected and transported rod accelerations and invalid strain.

    Args:
        device: Warp device alias.
        solver: Select the dense or recursive factorization.
        rolling: Mount on a rotating base when true.
    """
    model = bending_rod(rolling=rolling, order=1)
    link = model.spec.root
    run = model.prepare(
        backend="warp", device=device, dtype="float64", forward_dynamics_solver=solver
    )
    params = run.parameters()
    work = api.allocate_workspace(run, "forward_dynamics")
    motion = work.groups[model].motion_workspace
    assert (motion.planar_poses is not None) == (not rolling)
    assert (motion.planar_columns is not None) == (not rolling)
    assert (motion.motion_columns is None) == (not rolling)
    assert (work.groups[model].cuda_dense_stages is not None) == (
        run.device.is_cuda and solver == "dense"
    )
    q = wp.full(
        (1, model.num_generalized_coordinates), 0.2, dtype=wp.float64, device=device
    )
    state = run.state(params, q=q, v=wp.clone(q))
    terms = run.dynamics_terms(params, state)
    compensation_force = (
        terms.gravity_force.numpy()
        + terms.coriolis_force.numpy()
        + terms.passive_force.numpy()
    )
    expected = np.linalg.solve(terms.inertia_matrix.numpy()[0], -compensation_force[0])
    actual = run.forward_dynamics(params, state, workspace=work)
    np.testing.assert_allclose(actual.numpy()[0], expected, rtol=1e-9, atol=1e-10)
    invalid = params.at[link].set(
        reference_strain=wp.array(
            [[0.1, 0, 0, 1, 0, 0]], dtype=wp.float64, device=device
        )
    )
    with pytest.raises(NumericalError):
        run.forward_dynamics(invalid, state, workspace=work)


@pytest.mark.parametrize("solver", ["dense", "recursive"])
def test_rigid_aggregate_replay(device: str, solver: str) -> None:
    """Refresh one world's rigid rod during graph replay, including recovery.

    Args:
        device: Warp device alias.
        solver: Method used to solve the projected equations.
    """
    if device == "cpu":
        pytest.skip("CUDA graph replay requires CUDA")
    model = mixed_rod_tree()
    spacer = model.spec.links[1]
    run = model.prepare(
        backend="warp",
        device=device,
        num_worlds=2,
        dtype="float64",
        forward_dynamics_solver=solver,
    )
    params = (
        run.parameters().at[spacer].set(length=run.import_arrays(np.array([0.05, 0.1])))
    )
    state = run.state(params)
    work = api.allocate_workspace(run, _FORWARD)
    out = api.allocate_output(run, _FORWARD)
    status = run.status()

    def evaluate() -> None:
        """Reset diagnostics and write accelerations into the captured buffers."""
        status.clear()
        run.forward_dynamics(
            params, state, workspace=work, out=out, status=status, errors="return"
        )

    evaluate()
    initial = out.numpy().copy()
    with wp.ScopedCapture(device=device) as capture:
        evaluate()
    for length in (0.12, -0.1, 0.07, 0.1):
        params[spacer].length.assign(np.array([0.05, length]))
        wp.capture_launch(capture.graph)
        np.testing.assert_array_equal(out.numpy()[0], initial[0])
        if length < 0:
            np.testing.assert_array_equal(
                status.code.numpy(), [0, StatusCode.INVALID_INPUT]
            )
            continue
        status.raise_if_failed()
        terms = run.dynamics_terms(params, state)
        expected = np.linalg.solve(
            terms.inertia_matrix.numpy()[1], -terms.gravity_force.numpy()[1]
        )
        np.testing.assert_allclose(out.numpy()[1], expected, rtol=1e-10, atol=1e-10)
        if length != 0.1:
            assert not np.allclose(out.numpy()[1], initial[1])


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_planar_site_replay(device: str, dtype: str) -> None:
    """Exercise all four planar terms as physical fields and validity change.

    Args:
        device: Warp device alias.
        dtype: Native input and destination precision.
    """
    if device == "cpu":
        pytest.skip("Independent site projection requires CUDA")
    link = sm.LinkSpec(
        "rod",
        length=0.2,
        density=1000.0,
        strain_plane="xy",
        cross_section=sm.CrossSection.circular(radius=0.01),
        material=sm.IsotropicMaterial(1e6, 0.3),
    )
    model = sm.ModelSpec(link).build(
        spatial_discretization=sm.GVS.legendre(
            order=0, strain_components=("kappa_z", "sigma_x", "sigma_y")
        )
    )
    run = model.prepare(backend="warp", device=device, num_worlds=2, dtype=dtype)
    params = (
        run.parameters()
        .at[link]
        .set(length=run.import_arrays(np.array([0.15, 0.2], dtype=dtype)))
    )
    reference_strain = np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]] * 2, dtype=dtype)
    params = params.at[link].set(reference_strain=run.import_arrays(reference_strain))
    state = run.state(params)
    state.v.fill_(0.1)
    work = api.allocate_workspace(run, "dynamics_terms")
    stages = work.groups[model].cuda_dense_stages
    assert stages.fuse_planar_motion_and_projection
    assert stages.valid.size == 0
    out = api.allocate_output(run, "dynamics_terms")
    status = run.status()

    def evaluate() -> None:
        """Record results and diagnostics into the same buffers for replay."""
        status.clear()
        run.dynamics_terms(
            params, state, out=out, status=status, workspace=work, errors="return"
        )

    evaluate()
    with wp.ScopedCapture(device=device) as capture:
        evaluate()
    for length, bend, twist in (
        (0.25, 0.2, 0.0),
        (0.15, np.nan, 0.0),
        (0.15, 0.2, 0.1),
        (0.22, -0.1, 0.0),
    ):
        # A finite twist passes input validation but violates the planar strain domain.
        invalid = np.isnan(bend) or twist != 0
        reference_strain[1, 0] = twist
        params[link].reference_strain.assign(reference_strain)
        params[link].length.assign(np.array([0.15, length], dtype=dtype))
        state.q.assign(np.array([[0.5, 0.01, 0], [bend, -0.01, 0.02]], dtype=dtype))
        wp.capture_launch(capture.graph)
        np.testing.assert_array_equal(
            status.code.numpy(), [0, StatusCode.INVALID_INPUT if invalid else 0]
        )
        for name in (
            "inertia_matrix",
            "coriolis_force",
            "gravity_force",
            "passive_force",
        ):
            values = getattr(out, name).numpy()
            assert np.isfinite(values[0]).all()
            if invalid:
                assert np.isnan(values[1]).all()
            else:
                reference = getattr(run, name)(params, state)
                np.testing.assert_allclose(values, reference.numpy(), atol=1e-11)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_mixed_assembly_replay(device: str, dtype: str) -> None:
    """Capture unequal layouts and check the four exported term buffers.

    Args:
        device: Warp device alias.
        dtype: Native parameter and destination precision.
    """
    if device == "cpu":
        pytest.skip("Mixed CUDA assembly requires CUDA")
    planar = bending_rod(rolling=False)
    spatial = serial_model()
    run = ModelRuntime.from_models(
        [planar, spatial, planar], backend="warp", device=device, dtype=dtype
    )
    params = run.parameters()
    state = run.state(params)
    work = api.allocate_workspace(run, "dynamics_terms")
    out = api.allocate_output(run, "dynamics_terms")
    status = run.status()
    assert work._cuda_batch.num_terms == 2 * 4 + 8**2 + 3 * 8

    def evaluate() -> None:
        """Reset diagnostics before each captured evaluation."""
        status.clear()
        run.dynamics_terms(
            params, state, out=out, status=status, workspace=work, errors="return"
        )

    evaluate()
    with patch.object(wp, "launch", wraps=wp.launch) as launches:
        operation = run.query("dynamics_terms").bind(
            params, state, out=out, status=status, workspace=work
        )
    names = [call.args[0].key for call in launches.call_args_list if call.args]
    assert names.count("gather_dynamics_inputs_cuda_kernel") == 1
    assert names.count("export_dynamics_terms_cuda_kernel") == 1
    operation.launch()
    with wp.ScopedCapture(device=device) as capture:
        evaluate()
    for value in (0.2, np.nan, 0.3):
        state[planar].q.assign(np.array([[0.1], [value]], dtype=dtype))
        wp.capture_launch(capture.graph)
        np.testing.assert_array_equal(
            status.code.numpy(),
            [0, 0, StatusCode.INVALID_INPUT if np.isnan(value) else 0],
        )
        for name in (
            "inertia_matrix",
            "coriolis_force",
            "gravity_force",
            "passive_force",
        ):
            standalone, _ = getattr(run, name)(params, state, errors="return")
            for model in (spatial, planar):
                np.testing.assert_allclose(
                    getattr(out[model], name).numpy(),
                    standalone[model].numpy(),
                    atol=1e-12,
                    equal_nan=True,
                )


@pytest.mark.parametrize("name", ["inertia_matrix", "gravity_force", "coriolis_force"])
def test_component_storage(device: str, name: str) -> None:
    """Check CUDA storage and individual projections against all terms.

    Args:
        device: Warp device alias.
        name: Requested inertia or force component.
    """
    if device == "cpu":
        pytest.skip("Staged projection requires CUDA")
    model = serial_model()
    run = ModelRuntime.from_models(
        [model] * 3, backend="warp", device=device, dtype="float64"
    )
    params = run.parameters()
    state = run.state(params)
    n = model.num_generalized_velocities
    state[model].v.assign(np.arange(3 * n, dtype=float).reshape(3, n) * 0.01)
    work = api.allocate_workspace(run, name)
    group = work.groups[model]
    sites = group.cuda_dense_stages.sites
    inertia = name == "inertia_matrix"
    samples = group.motion_workspace.strain_basis.contractions
    assert samples.shape[1] == (4 if name == "coriolis_force" else 2)
    assert group.dynamics_workspace.terms.shape == (3, n**2 if inertia else n)
    assert sites.loads.shape[2] == (1 if inertia else n + 1)
    assert sites.loads.strides[1] == 8
    assert (sites.columns is None) == (not inertia)
    assert (sites.moments is None) == (not inertia)
    expected = getattr(run.dynamics_terms(params, state), name)
    actual = getattr(run, name)(params, state, workspace=work)
    np.testing.assert_allclose(actual.numpy(), expected.numpy(), atol=1e-12)


@pytest.mark.parametrize("width", [1, 2, 3, 5, 12, 31, 32, 33, 67])
@pytest.mark.parametrize("inertia_only", [False, True])
def test_dense_panels(device: str, width: int, inertia_only: bool) -> None:
    """Check complete and partial panels, multiple loads and a failed pivot.

    Args:
        device: Warp device alias.
        width: Matrix dimension on either side of a panel boundary.
        inertia_only: Skip the first load for a physical inertia response.
    """
    if device == "cpu":
        pytest.skip("Cooperative Cholesky requires CUDA")
    rng = np.random.default_rng(width)
    basis = rng.normal(size=(3, width, width))
    matrix = basis @ basis.transpose(0, 2, 1) + np.eye(width)
    matrix[1, -1, -1] = 0.0
    matrix[1, -1, :] = 0.0
    matrix[1, :, -1] = 0.0
    forces = rng.normal(size=(3, 3 * width))
    data = np.concatenate([matrix.reshape(3, -1), forces], axis=1)
    packed = wp.array(data, dtype=wp.float64, device=device)
    operands = rng.normal(size=(3, 3 * width))
    result = wp.full((3, width), -1.0, dtype=wp.float64, device=device)
    codes = wp.zeros(3, dtype=int, device=device)
    threads_per_world = dense_threads_per_world(width)
    wp.launch(
        kernels.solve_forward_dynamics_cuda_kernel,
        dim=3 * threads_per_world,
        block_dim=32,
        device=device,
        inputs=[
            wp.array(operands, dtype=wp.float64, device=device),
            0,
            width,
            threads_per_world,
            packed,
            inertia_only,
            wp.zeros((1, 3, 3 * width + 1), dtype=wp.float64, device=device),
        ],
        outputs=[result, codes],
    )
    np.testing.assert_array_equal(codes.numpy(), [0, StatusCode.SINGULAR, 0])
    valid = [0, 2]
    if inertia_only:
        np.testing.assert_array_equal(result.numpy(), -1.0)
    else:
        assert np.isnan(result.numpy()[1]).all()
        rhs = operands[:, 2 * width :] - forces.reshape(3, 3, width).sum(axis=1)
        np.testing.assert_allclose(
            np.einsum("bij,bj->bi", matrix[valid], result.numpy()[valid]),
            rhs[valid],
            atol=1e-11,
        )
    loads = rng.normal(size=(1, 4, width))
    solutions = wp.empty((3, 4, width), dtype=wp.float64, device=device)
    factors = EffectiveInertiaFactors(3, width, dense_cholesky_factor=packed)
    factors.solve_generalized_loads(
        wp.array(loads, dtype=wp.float64, device=device), solutions
    )
    np.testing.assert_allclose(
        solutions.numpy()[valid] @ matrix[valid],
        np.repeat(loads, 2, axis=0),
        atol=1e-11,
    )


@pytest.mark.parametrize("cells", [1, 2])
@pytest.mark.parametrize("order", [2, 5])
@pytest.mark.parametrize("solver", ["dense", "recursive"])
def test_motion_column_edges(device: str, order: int, solver: str, cells: int) -> None:
    """Compare an odd tile boundary and a second pass through the CUDA warp.

    Args:
        device: Warp device alias.
        order: Polynomial degree giving nine or thirty-six local columns.
        solver: Staged forward dynamics method.
        cells: Use two cells to exercise shifts across a clipped path.
    """
    if device == "cpu":
        pytest.skip("Cooperative motion columns require CUDA")
    components = ("kappa_x", "kappa_y", "kappa_z")
    if order == 5:
        components += ("sigma_x", "sigma_y", "sigma_z")
    link = uniform_rod("rod", 0.2)
    spec = sm.ModelSpec(link)
    if cells == 2:
        spec = spec.with_inertias(
            sm.InertiaSpec("payload", link.frame(s=0.13), mass=0.035)
        )
    model = spec.build(
        spatial_discretization=sm.GVS.legendre(
            order=order,
            cells=cells,
            strain_components=components,
            quadrature=sm.GaussLegendre(points=12, intervals=2),
        )
    )
    run = model.prepare(
        backend="warp",
        device=device,
        num_worlds=5,
        dtype="float64",
        forward_dynamics_solver=solver,
    )
    params = run.parameters()
    rng = np.random.default_rng(171)
    shape = (5, model.num_generalized_velocities)
    state = run.state(
        params,
        q=wp.array(rng.normal(scale=0.01, size=shape), device=device),
        v=wp.array(rng.normal(scale=0.2, size=shape), device=device),
    )
    reference = model.prepare(
        backend="warp",
        device=device,
        num_worlds=5,
        dtype="float64",
        forward_dynamics_solver="dense",
    )
    dense_params = reference.parameters()
    expected = reference.forward_dynamics(
        dense_params,
        reference.state(dense_params, q=state.q, v=state.v),
        workspace=api.allocate_workspace(reference, _FORWARD, fused=True),
    )
    work = api.allocate_workspace(run, _FORWARD)
    group = work.groups[model]
    assert group.cuda_strain is not None
    if solver == "recursive":
        assert group.cuda_recursive_stages.parallel_motion_columns == (cells == 1)
    if solver == "recursive" and cells == 2:
        prefixes = group.factors.column_prefixes.numpy()
        assert np.any(prefixes[:, 2] == len(components) * (order + 1))
    if solver == "dense":
        axis = (shape[1] + 1) // 2
        assert group.cuda_dense_stages.num_inertia_tiles == axis * (axis + 1) // 2
    actual = run.forward_dynamics(params, state, workspace=work)
    np.testing.assert_allclose(actual.numpy(), expected.numpy(), rtol=1e-8, atol=1e-8)


def test_packed_tree_projection(device: str) -> None:
    """Check sparse packed columns against individual tree and chain queries.

    Args:
        device: Device on which to compare mixed and standalone assembly.
    """
    if device == "cpu":
        pytest.skip("Packed projection requires CUDA")
    tree, chain = mixed_rod_tree(), serial_model()
    runtime = ModelRuntime.from_models(
        [tree, chain, tree], backend="warp", device=device, dtype="float64"
    )
    params = runtime.parameters()
    state = runtime.state(params)
    state[tree].q.fill_(0.12)
    state[tree].v.fill_(0.15)
    terms = api.allocate_output(runtime, "dynamics_terms")
    operation = runtime.query("dynamics_terms").bind(
        params, state, out=terms, status=runtime.status()
    )
    operation.warmup()
    single = tree.prepare(backend="warp", device=device, dtype="float64", num_worlds=2)
    physical = single.parameters()
    expected = single.dynamics_terms(
        physical, single.state(physical, q=state[tree].q, v=state[tree].v)
    )
    for field in ("inertia_matrix", "coriolis_force", "gravity_force", "passive_force"):
        np.testing.assert_allclose(
            getattr(terms[tree], field).numpy(),
            getattr(expected, field).numpy(),
            atol=1e-12,
        )


@pytest.mark.parametrize("query", ["dynamics_terms", "forward_dynamics"])
def test_packed_bending_components(device: str, query: str) -> None:
    """Allocate a single contraction per sampled node on a bending rod.

    Args:
        device: Warp device for the mixed layout.
        query: Dense assembly or recursive solve.
    """
    if device == "cpu":
        pytest.skip("CUDA contraction storage")
    rod = bending_rod(rolling=False, order=3)
    other = serial_model()
    run = ModelRuntime.from_models(
        [rod, other, rod],
        backend="warp",
        device=device,
        forward_dynamics_solver="recursive",
    )
    work = api.allocate_workspace(run, query)
    launches = [kernel.key for kernel, _, _ in work._cuda_batch.launches]
    for name in (
        "contract_strain_components_cuda_kernel",
        "evaluate_increments_groups_cuda_kernel",
        "evaluate_groups_columns_cuda_kernel",
    ):
        assert launches.count(name) == 1
    if query == "forward_dynamics":
        levels = work.groups[other].cuda_recursive_stages.motion.levels
        assert launches.count("compose_trees_cuda_kernel") == len(levels)
        for name in (
            "initialize_mixed_trees",
            "compose_group_columns",
            "project_mixed_trees",
            "project_mixed_tree_columns",
        ):
            assert launches.count(f"{name}_cuda_kernel") == 1
    row = next(
        group for group in work._cuda_batch.owners if group.operands.shape[0] == 2
    )
    slots = row.component_slots.numpy()
    active = slots[slots >= 0]
    assert len(active) > 0
    np.testing.assert_array_equal(active, np.arange(len(active)))
    assert np.all(np.count_nonzero(slots >= 0, axis=1) <= 1)
    assert row.contractions.shape == (len(active), 5, 2)


@pytest.mark.parametrize("plane", ["xy", None])
@pytest.mark.parametrize("packed", [False, True])
def test_fixed_transform_columns(device: str, plane: str | None, packed: bool) -> None:
    """Transport columns through a rotated base and offset mass frames at forks.

    Args:
        device: CUDA device used for capture and replay.
        plane: Use native planar storage for xy and spatial storage otherwise.
        packed: Interleave the rod with a layout using dependent columns.
    """
    if device == "cpu":
        pytest.skip("Parallel column propagation requires CUDA")
    link = uniform_rod("rod", 0.2, strain_plane=plane)
    mount = sm.JointSpec.fixed(
        parent_xform=sm.Transform(xyz=(0.02, 0.01, 0.0), rpy=(0.0, 0.0, 0.35))
    )
    offset = sm.Transform(xyz=(0.01, 0.01, 0.0))
    model = (
        sm.ModelSpec(link, root_joint=mount, gravity=(0.0, -9.81, 0.0))
        .with_inertias(
            sm.InertiaSpec(
                "sensor", link.frame(fraction=0.37).offset(offset), mass=0.01
            ),
            sm.InertiaSpec("payload", link.tip.offset(offset), mass=0.08),
        )
        .build(
            spatial_discretization=sm.GVS.legendre(
                order=3, strain_components=("kappa_z",)
            )
        )
    )
    models = [model, floating_rod_with_payload(), model] if packed else [model, model]
    run = ModelRuntime.from_models(
        models,
        backend="warp",
        device=device,
        dtype="float64",
        forward_dynamics_solver="recursive",
    )
    reference = model.prepare(
        backend="warp",
        device="cpu",
        num_worlds=2,
        dtype="float64",
        forward_dynamics_solver="dense",
    )
    params, cpu_params = run.parameters(), reference.parameters()
    state, cpu_state = run.state(params), reference.state(cpu_params)
    work = api.allocate_workspace(run, _FORWARD)
    stages = work.groups[model].cuda_recursive_stages
    assert stages.parallel_motion_columns and stages.has_fixed_transforms
    assert stages.elimination_config.is_planar == (plane == "xy")
    assert stages.motion.nodes is None and stages.motion.ranges is None
    if packed:
        launches = {kernel.key: args for kernel, _, args in work._cuda_batch.launches}
        assert (
            launches["compose_group_columns_cuda_kernel"][0]
            is launches["evaluate_increments_groups_cuda_kernel"][0]
        )
    out = api.allocate_output(run, _FORWARD)
    status = run.status()
    run.forward_dynamics(params, state, out=out, workspace=work)
    with wp.ScopedCapture(device=device) as capture:
        status.clear()
        run.forward_dynamics(
            params, state, out=out, status=status, workspace=work, errors="return"
        )
    rng = np.random.default_rng(24)
    for _ in range(2):
        q = rng.normal(0, 0.01, cpu_state.q.shape)
        v = rng.normal(0, 0.1, cpu_state.v.shape)
        for runtime, target in ((run, state[model]), (reference, cpu_state)):
            target.assign(q=runtime.import_arrays(q), v=runtime.import_arrays(v))
        wp.capture_launch(capture.graph)
        status.raise_if_failed()
        expected = reference.forward_dynamics(cpu_params, cpu_state)
        np.testing.assert_allclose(
            (out[model] if packed else out).numpy(),
            expected.numpy(),
            rtol=1e-8,
            atol=1e-8,
        )


@pytest.mark.parametrize("solver", ["dense", "recursive"])
def test_packed_motion_replay(device: str, solver: str) -> None:
    """Compare interleaved planar and floating rods with CPU dynamics after edits.

    Args:
        device: Warp device for graph capture.
        solver: Factorization used on the GPU.
    """
    if device == "cpu":
        pytest.skip("Packed motion replay requires CUDA")
    floating = floating_rod_with_payload()
    bending = bending_rod(rolling=False, order=3)
    scalar = bending_rod(rolling=False)
    spatial = bending_rod(rolling=False, plane=None, order=2)
    models = [floating, scalar, bending, floating, bending, spatial]
    run = ModelRuntime.from_models(
        models,
        backend="warp",
        device=device,
        dtype="float64",
        forward_dynamics_solver=solver,
    )
    reference = ModelRuntime.from_models(
        models,
        backend="warp",
        device="cpu",
        dtype="float64",
        forward_dynamics_solver="dense",
    )
    params, cpu_params = run.parameters(), reference.parameters()
    state, cpu_state = run.state(params), reference.state(cpu_params)
    rng = np.random.default_rng(39014)
    for model in (floating, bending, scalar, spatial):
        q = rng.normal(0, 0.008, state[model].q.shape)
        v = rng.normal(0, 0.03, state[model].v.shape)
        if model is floating:
            q[:, 3:7] = [0, 0, 0, 1]
        for target, runtime in ((state, run), (cpu_state, reference)):
            target[model].assign(q=runtime.import_arrays(q), v=runtime.import_arrays(v))
    work = api.allocate_workspace(run, "forward_dynamics")
    if solver == "recursive":
        for model in (bending, spatial, scalar):
            stages = work.groups[model].cuda_recursive_stages
            assert not stages.motion.levels
            assert stages.parallel_motion_columns == (model is not scalar)
        assert not work.groups[floating].cuda_recursive_stages.parallel_motion_columns
        sites = work.groups[scalar].cuda_recursive_stages.projected_sites
        assert sites.active_columns.size == 0
        assert sites.inertia.size == sites.wrench.size == 0
        assert sites.stress.size == sites.weights.size == 0
    out = api.allocate_output(run, "forward_dynamics")
    status = run.status()

    def evaluate() -> None:
        """Refresh all layouts in a single captured evaluation."""
        status.clear()
        run.forward_dynamics(
            params, state, out=out, status=status, workspace=work, errors="return"
        )

    evaluate()
    status.raise_if_failed()
    with wp.ScopedCapture(device=device) as capture:
        evaluate()
    # The payload crosses a cell boundary, leaves the rod and then recovers.
    for length in (0.25, 0.15, 0.08, 0.2):
        for fields in (params, cpu_params):
            fields[floating][floating.spec.root].length.fill_(length)
        for inputs in (state, cpu_state):
            inputs[spatial].q.fill_(length * 0.1)
            inputs[bending].v.fill_(-length)
        wp.capture_launch(capture.graph)
        expected, cpu_status = reference.forward_dynamics(
            cpu_params, cpu_state, errors="return"
        )
        np.testing.assert_array_equal(status.code.numpy(), cpu_status.code.numpy())
        np.testing.assert_array_equal(
            np.flatnonzero(status.code.numpy()), [0, 3] if length < 0.09 else []
        )
        for model in (floating, bending, scalar, spatial):
            if model is floating and length < 0.09:
                continue
            np.testing.assert_allclose(
                out[model].numpy(), expected[model].numpy(), rtol=1e-8, atol=1e-8
            )


@pytest.mark.parametrize("inertia_only", [False, True])
@pytest.mark.parametrize("second_width", [31, 32, 33, 63, 64, 67, 129])
def test_independent_panels(device: str, inertia_only: bool, second_width: int) -> None:
    """Check unequal blocks around panel boundaries and isolate a failed pivot.

    Args:
        device: Warp device used for the CUDA factorization.
        inertia_only: Retain the factor without consuming the supplied loads.
        second_width: Coordinate count of the wider block.
    """
    if device == "cpu":
        pytest.skip("Cooperative panel factorization requires CUDA")
    rng = np.random.default_rng(37)
    widths = (3, second_width)
    worlds = 3
    total = sum(widths)
    initial = np.zeros((worlds, total, max(widths)))
    loads = rng.normal(size=(worlds, total))
    group = independent_blocks.IndependentBlocks()
    group.blocks = wp.array(
        [[0, 3, -1, 0, 0, 0], [3, total, -1, 0, 0, 0]], dtype=int, device=device
    )
    group.panels = wp.array([[0, 4], [1, 32]], dtype=wp.vec2i, device=device)
    group.panel_ends = wp.array([31, 127], dtype=int, device=device)
    group.dynamics = DynamicsWorkspace()
    group.dynamics.inertia_only = inertia_only
    group.result = wp.array(loads, dtype=wp.float64, device=device)
    group.block_status = wp.full((2, worlds), -1, dtype=int, device=device)
    group.status = wp.zeros(worlds, dtype=int, device=device)
    for start, width in zip((0, 3), widths, strict=True):
        a = rng.normal(size=(worlds, width, width))
        initial[:, start : start + width, :width] = a @ a.transpose(0, 2, 1) + np.eye(
            width
        )
    initial[1, -1, -1] = -1
    group.factors = wp.array(initial, dtype=wp.float64, device=device)
    wp.launch(
        independent_blocks.solve_kernel(max(widths), packed=False),
        dim=128,
        inputs=[group],
        device=device,
        block_dim=32,
    )
    np.testing.assert_array_equal(
        group.block_status.numpy(), [[0, 0, 0], [0, StatusCode.SINGULAR, 0]]
    )
    solved = group.result.numpy()
    if inertia_only:
        np.testing.assert_array_equal(solved, loads)
    for start, width in zip((0, 3), widths, strict=True):
        rows = slice(start, start + width)
        valid = [0, 2] if start else [0, 1, 2]
        lower = np.tril(group.factors.numpy()[valid, rows, :width])
        pivots = np.diagonal(lower, axis1=1, axis2=2)
        matrix = initial[valid, rows, :width]
        np.testing.assert_allclose(
            lower.transpose(0, 2, 1) @ (lower / pivots[..., None]), matrix, atol=1e-11
        )
        if not inertia_only:
            np.testing.assert_allclose(
                np.einsum("wij,wj->wi", matrix, solved[valid, rows]),
                loads[valid, rows],
                atol=1e-11,
            )


@pytest.mark.parametrize("deeper_plane", ["xy", None])
def test_asymmetric_tree_depths(device: str, deeper_plane: str | None) -> None:
    """Compare unequal branches with independent solves across a warp boundary.

    Args:
        device: Warp device for mixed projection.
        deeper_plane: Strain plane of the deeper tree, or None for spatial motion.
    """
    if device == "cpu":
        pytest.skip("Mixed projection requires CUDA")
    root, left, right, tip = (
        sm.LinkSpec(
            name,
            length=0.15,
            density=1000.0,
            cross_section=sm.CrossSection.circular(radius=0.01),
            material=sm.IsotropicMaterial(2e6, 0.45),
            strain_plane=deeper_plane,
        )
        for name in ("root", "left", "right", "tip")
    )
    tree = (
        sm.ModelSpec(root)
        .attach(left, parent=root.tip)
        .attach(right, parent=root.tip)
        .attach(tip, parent=left.tip)
        .build(
            spatial_discretization=sm.GVS.legendre(
                order=1, strain_components=("kappa_z",)
            )
        )
    )
    rod = bending_rod(rolling=False, plane="xy" if deeper_plane is None else None)
    options = {
        "backend": "warp",
        "device": device,
        "dtype": "float64",
        "forward_dynamics_solver": "recursive",
    }
    run = ModelRuntime.from_models([rod, tree] + [rod] * 32, **options)
    params = run.parameters()
    state = run.state(params)
    rng = np.random.default_rng(436)
    for model in run.groups:
        state[model].assign(
            **{
                field: run.import_arrays(rng.normal(0, 0.01, state[model].q.shape))
                for field in ("q", "v")
            }
        )
    method = SemiImplicitEuler()
    result = run.integrator(method, dt=1e-5).rollout(params, state, duration=3e-5)
    for model, rows in run.groups.items():
        reference = model.prepare(num_worlds=len(rows), **options)
        fields = reference.parameters()
        initial = reference.state(fields, q=state[model].q, v=state[model].v)
        expected = reference.integrator(method, dt=1e-5).rollout(
            fields, initial, duration=3e-5
        )
        for field in ("q", "v"):
            np.testing.assert_allclose(
                getattr(result.state[model], field).numpy(),
                getattr(expected.state, field).numpy(),
                rtol=1e-9,
                atol=1e-11,
            )


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_term_export_recovery(device: str, dtype: str) -> None:
    """Check every destination after a single invalid input and recovery.

    Args:
        device: CPU or CUDA device.
        dtype: Precision of the four destination arrays.
    """
    model = bending_rod(rolling=False)
    runtime = model.prepare(backend="warp", num_worlds=3, device=device, dtype=dtype)
    params = runtime.parameters()
    state = runtime.state(params)
    output = api.allocate_output(runtime, "dynamics_terms")
    status = runtime.status()
    operation = runtime.query("dynamics_terms").bind(
        params, state, out=output, status=status
    )
    for value in (0.2, np.nan, 0.3):
        state.q.assign(np.array([[0.1], [value], [0.25]], dtype=dtype))
        status.clear()
        operation.launch()
        failed = np.array([False, np.isnan(value), False])
        np.testing.assert_array_equal(status.code.numpy() != 0, failed)
        for name in (
            "inertia_matrix",
            "coriolis_force",
            "gravity_force",
            "passive_force",
        ):
            entries = getattr(output, name).numpy()
            assert np.isfinite(entries[~failed]).all()
            assert np.isnan(entries[failed]).all()
