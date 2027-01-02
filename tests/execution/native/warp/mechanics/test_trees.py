"""Warp open tree mechanics, mixed model batches and CUDA replay."""

from dataclasses import replace

import numpy as np
import pytest
import warp as wp

from soromox import (
    IntegrationMethod,
    LinearlyImplicitEuler,
    ModelRuntime,
    SemiImplicitEuler,
)
from soromox import model as sm
from soromox.execution.status import StatusCode
from soromox.execution.warp import api
from soromox.execution.warp.mechanics.cuda.scheduling import bind_cuda_trees
from soromox.execution.warp.mechanics.kernels.cuda import (
    block_elimination,
    tree_batches,
)
from soromox.execution.warp.mechanics.queries import factor_inertia
from tests.cases.mechanisms import (
    compliant_arm,
    hinged_tree,
    mixed_rod_tree,
    mixed_tree,
    uniform_rod,
)
from tests.execution.derivative_cases import check_forward_dynamics_derivatives
from tests.execution.mechanical_cases import (
    check_branch_failures,
    check_hinged_tree,
    check_inertia_rank,
    check_mixed_tree,
    check_nested_tree,
)


@pytest.mark.parametrize(
    "model", [mixed_tree(), mixed_rod_tree()], ids=["hinge", "rigid_rod"]
)
def test_tree_derivatives(device: str, model: sm.Model) -> None:
    """Check both directions through a shared GVS trunk and its child loads.

    Args:
        device: Warp CPU or CUDA device.
        model: Branches carrying a rigid tool or a distributed rigid rod.
    """
    run = model.prepare(
        backend="warp",
        device=device,
        dtype="float64",
        num_worlds=2,
        forward_dynamics_solver="recursive",
    )
    check_forward_dynamics_derivatives(run, lambda x: x.numpy())


@pytest.mark.parametrize("solver", ["dense", "recursive"])
def test_hinged_tree(device: str, solver: str) -> None:
    """Check the Y mechanism against independent rigid body mechanics.

    Args:
        device: Warp device.
        solver: Solver used to recover coupled accelerations.
    """
    run = hinged_tree(reverse=solver == "recursive").prepare(
        backend="warp",
        device=device,
        dtype="float64",
        num_worlds=2,
        forward_dynamics_solver=solver,
    )
    check_hinged_tree(run, lambda x: x.numpy())


def test_interior_fork(device: str) -> None:
    """Check two branches mounted on a variable strain trunk.

    Args:
        device: Warp device.
    """
    check_mixed_tree(
        lambda model: model.prepare(
            backend="warp", device=device, dtype="float64", num_worlds=2
        ),
        lambda x: x.numpy(),
    )


@pytest.mark.parametrize("siblings", [1, 127])
def test_branch_workspace(device: str, siblings: int) -> None:
    """Keep scratch proportional to the selected path as the fork widens.

    Args:
        device: Warp CPU or CUDA device.
        siblings: Number of branches preceding the selected child.
    """
    root = uniform_rod("root", 0.2)
    spec = sm.ModelSpec(root)
    for i in range(siblings + 1):
        child = uniform_rod(f"child{i}", 0.1)
        joint = sm.JointSpec.revolute(f"hinge{i}", axis=(0, 0, 1))
        spec = spec.attach(child, parent=root.tip, joint=joint)
    model = spec.build(
        spatial_discretization=sm.GVS.legendre(order=0, strain_components=("kappa_z",))
    )
    run = model.prepare(backend="warp", device=device, dtype="float64", num_worlds=2)
    workspace = api.allocate_workspace(run, "jacobian", target=child.tip)
    group = workspace.groups[model]
    assert group.motion_workspace.motion_columns.shape == (2, 4, 3)
    np.testing.assert_equal(
        group.dof_indices.numpy(), [0, 2 * siblings + 1, 2 * siblings + 2]
    )
    params = run.parameters()
    jac = run.jacobian(
        params, run.state(params), child.tip, workspace=workspace
    ).numpy()
    np.testing.assert_equal(jac[:, :, 1:-2], 0)
    np.testing.assert_allclose(jac[:, 2, [0, -2, -1]], [[0.2, 1, 0.1]] * 2)


@pytest.mark.parametrize("method", [SemiImplicitEuler(), LinearlyImplicitEuler()])
def test_replace_and_advance_trees(device: str, method: IntegrationMethod) -> None:
    """Compare surviving rows with independent steps computed before each edit.

    Args:
        device: Warp CPU or CUDA device.
        method: Velocity update for the original and replacement layouts.
    """
    rigid = hinged_tree()
    rod = mixed_tree(fraction=(0.35, 0.75, 0.5))
    other = hinged_tree()
    chain = compliant_arm().build()
    run = ModelRuntime.from_models(
        [rigid, rod, rigid, rod, chain, rod],
        backend="warp",
        device=device,
        dtype="float64",
        forward_dynamics_solver="recursive",
    )
    lengths = np.array([0.2, 0.24, 0.28])
    params = (
        run.parameters().at[rod][rod.spec.root].set(length=run.import_arrays(lengths))
    )
    state, control = run.allocate_state(), run.control()
    for model in (rigid, rod):
        rows = state[model]
        values = np.arange(1, rows.q.size + 1, dtype=float).reshape(rows.q.shape)
        rows.q.assign(0.01 * values)
        rows.v.assign(-0.02 * values)

    # Replacement can reuse the input buffers. Save independent references first.
    expected = {}
    for model in (rigid, rod, chain, other):
        count = len(run.groups.get(model, ()))
        local = model.prepare(
            backend="warp", device=device, dtype="float64", num_worlds=count or 1
        )
        fields = local.parameters()
        if model is rod:
            fields = fields.at[rod.spec.root].set(length=local.import_arrays(lengths))
        reference = local.allocate_state()
        if count:
            reference.q.assign(state[model].q)
            reference.v.assign(state[model].v)
        direct = local.integrator(method, dt=1e-5)
        for _ in range(2):
            reference = direct.step(fields, reference)
        expected[model] = reference.q.numpy().copy(), reference.v.numpy().copy()

    for removed, world in enumerate((1, 3), start=1):
        result = run.replace_models({world: other}, params, state, control)
        run, params, state, control = (
            result.runtime,
            result.params,
            result.state,
            result.control,
        )
        assert state[rigid].world_ids == (0, 2)
        assert state[rod].world_ids == (1, 3, 5)[removed:]
        assert state[other].world_ids == (1, 3)[:removed]
        np.testing.assert_equal(
            params[rod][rod.spec.root].length.numpy(), lengths[removed:]
        )
        solver = run.integrator(method, dt=1e-5)
        rollout = solver.rollout(params, state, control, duration=2e-5)
        for model in run.groups:
            actual = rollout.continuation.state[model]
            for values, baseline in zip(
                (actual.q, actual.v), expected[model], strict=True
            ):
                if model is rod:
                    baseline = baseline[removed:]
                elif model is other:
                    baseline = np.repeat(baseline, removed, axis=0)
                np.testing.assert_allclose(
                    values.numpy(), baseline, atol=1e-10, rtol=1e-10
                )
    if wp.get_device(device).is_cuda:
        status = run.status()
        graph = solver.capture(params, state, control, steps=2, status=status)
        graph.launch()
        status.raise_if_failed()
        for model in run.groups:
            np.testing.assert_allclose(
                state[model].v.numpy(),
                rollout.continuation.state[model].v.numpy(),
                atol=1e-10,
            )


def test_nested_rollout(device: str) -> None:
    """Advance a nested tree with one internal drive.

    Args:
        device: Warp CPU or CUDA device.
    """
    check_nested_tree(
        lambda model: model.prepare(
            backend="warp",
            device=device,
            num_worlds=2,
            dtype="float64",
            forward_dynamics_solver="recursive",
        ),
        lambda x: x.numpy(),
    )


def test_branch_failures(device: str) -> None:
    """Check failed and recovered worlds after branch substitution.

    Args:
        device: Warp CPU or CUDA device.
    """
    check_branch_failures(
        lambda model: model.prepare(
            backend="warp",
            device=device,
            num_worlds=3,
            dtype="float64",
            forward_dynamics_solver="recursive",
        ),
        lambda x: x.numpy(),
    )


def test_branch_schedule(device: str) -> None:
    """Pack each serial stretch between forks into one CUDA task.

    Args:
        device: Warp CPU or CUDA device.
    """
    root, left, right, end = [
        uniform_rod(name, 0.1) for name in ("root", "left", "right", "end")
    ]
    spec = (
        sm.ModelSpec(root).attach(left, parent=root.tip).attach(right, parent=root.tip)
    )
    model = spec.attach(end, parent=left.tip).build(
        spatial_discretization=sm.GVS.legendre(order=1, strain_components=("kappa_z",))
    )
    run = model.prepare(
        backend="warp", device=device, num_worlds=3, forward_dynamics_solver="recursive"
    )
    group = api.allocate_workspace(run, "forward_dynamics").groups[model]
    if device == "cpu":
        assert group.cuda_recursive_stages is None
        return
    tree = group.cuda_recursive_stages
    assert tree is not None
    assert tree.blocks.levels == ((0, 1), (1, 2))
    np.testing.assert_array_equal(tree.blocks.ranges.numpy(), [0, 1, 3, 4])
    np.testing.assert_array_equal(tree.blocks.nodes.numpy(), [0, 1, 2, 3])
    assert tree.block_status_codes.shape == (4, 3)
    assert group.motion_workspace.motion_columns.shape[2] == 2
    # Gauss sites lie on the branches. Only the physical fork splits the
    # motion schedule. The root includes the identity and its tip, and
    # only the longer child branch crosses another link boundary.
    assert tree.motion.levels == tree.blocks.levels
    sites = len(model.link_layouts[0].quadrature.fractions)
    np.testing.assert_array_equal(
        np.diff(tree.motion.ranges.numpy()), [sites + 2, 2 * sites + 1, sites]
    )


def test_block_site_projection(device: str) -> None:
    """Size the CUDA projection by the actual width of each source block.

    Args:
        device: Warp CPU or CUDA device.
    """
    model = mixed_tree()
    run = model.prepare(
        backend="warp",
        device=device,
        num_worlds=3,
        dtype="float64",
        forward_dynamics_solver="recursive",
    )
    work = api.allocate_workspace(run, "forward_dynamics")
    group = work.groups[model]
    if device == "cpu":
        assert group.cuda_recursive_stages is None
        return
    sites = group.cuda_recursive_stages.projected_sites
    widths = sites.ranges.numpy()[:, 1]
    assert set(widths) == {1, 2}
    offsets = sites.scratch_offsets.numpy()
    has_parent = offsets[:, 2] >= 0
    assert has_parent.any() and not has_parent.all()
    shared = (widths > 1) | has_parent
    np.testing.assert_array_equal(offsets[:, 0] >= 0, shared)
    assert sites.inertia.shape == sites.wrench.shape == (sum(shared), 3)
    assert sites.momentum.shape == (sum(widths[has_parent]), 3)
    pairs = sites.active_columns.numpy()
    np.testing.assert_array_equal(
        np.bincount(pairs[:, 0], minlength=len(widths)), np.where(widths > 1, widths, 0)
    )
    columns = sites.ranges.numpy()[pairs[:, 0], 2] + pairs[:, 1]
    assert len(np.unique(columns)) == len(columns)
    assert np.all(columns < sum(widths))
    assert sites.effort.shape == (sum(widths), 3)
    assert sites.inertia_triangle.shape == (sum(widths * (widths + 1) // 2), 3)
    assert group.dynamics_workspace.site_inertia_corrections is None
    params = run.parameters()
    state = run.state(params)
    reference = run.forward_dynamics(params, state, workspace=work).numpy().copy()
    # Inertia responses pass the boundary wrench to elimination even though
    # no load is applied. Poison the previous solve's scratch before reuse.
    sites.wrench.assign(np.full_like(sites.wrench.numpy(), np.nan))
    status = run.status()
    factor_inertia(group, params, state, status)
    status.raise_if_failed()
    np.testing.assert_array_equal(sites.wrench.numpy(), 0.0)
    # Every evaluation must refresh the projected loads before elimination.
    sites.effort.fill_(float("nan"))
    sites.momentum.fill_(float("nan"))
    sites.passive_force.fill_(float("nan"))
    sites.inertia_triangle.fill_(float("nan"))
    actual = run.forward_dynamics(params, state, workspace=work)
    np.testing.assert_array_equal(actual.numpy(), reference)


@pytest.mark.parametrize("order", [0, 1, 5, 6])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_branch_elimination(device: str, order: int, dtype: str) -> None:
    """Compare sibling blocks with dense dynamics across storage boundaries.

    Args:
        device: Warp CPU or CUDA device.
        dtype: Precision of public state and acceleration arrays.
        order: Polynomial degree on both children of the three-coordinate trunk.
    """
    trunk, left, right = (uniform_rod(name, 0.2) for name in ("trunk", "left", "right"))
    branch = sm.GVS.legendre(order=order, quadrature=sm.GaussLegendre(points=order + 2))
    model = (
        sm.ModelSpec(trunk)
        .attach(left, parent=trunk.tip)
        .attach(right, parent=trunk.tip)
        .build(
            spatial_discretization={
                trunk: sm.GVS.legendre(
                    order=0, strain_components=("kappa_y", "kappa_z", "sigma_x")
                ),
                left: branch,
                right: branch,
            }
        )
    )
    worlds = 9
    recursive, dense = (
        model.prepare(
            backend="warp",
            device=device,
            dtype=dtype if solver == "recursive" else "float64",
            num_worlds=worlds,
            forward_dynamics_solver=solver,
        )
        for solver in ("recursive", "dense")
    )
    params = recursive.parameters()
    reference_params = dense.parameters()
    for key, value in params._leaves.items():
        reference_params._leaves[key].assign(value.numpy().astype(float))
    shape = (worlds, model.num_generalized_velocities)
    rng = np.random.default_rng(53)
    state = recursive.state(
        params,
        q=recursive.import_arrays(rng.normal(0, 0.001, shape).astype(dtype)),
        v=recursive.import_arrays(rng.normal(0, 0.03, shape).astype(dtype)),
    )
    reference_state = dense.state(
        reference_params,
        q=dense.import_arrays(state.q.numpy().astype(float)),
        v=dense.import_arrays(state.v.numpy().astype(float)),
    )
    work = api.allocate_workspace(recursive, "forward_dynamics")
    stages = work.groups[model].cuda_recursive_stages
    if device != "cpu":
        assert stages.elimination_config.threads_per_group == 32
        sites = stages.projected_sites
        if order == 6:
            # The two 42-coordinate blocks run concurrently in separate scratch.
            size = (42 + 7) * (42 + 8) // 2
            assert sites.elimination_scratch.shape == (worlds, 2 * size)
            np.testing.assert_array_equal(
                sites.elimination_offsets.numpy(), [0, 0, size]
            )
            sites.elimination_scratch.fill_(float("nan"))
        else:
            assert sites.elimination_scratch is None

    actual = recursive.forward_dynamics(params, state, workspace=work)
    expected = dense.forward_dynamics(reference_params, reference_state)
    np.testing.assert_allclose(actual.numpy(), expected.numpy(), rtol=1e-7, atol=1e-6)

    # Check the physical balance with FP64 operands, allowing for rounding
    # the returned acceleration before multiplying by the inertia.
    acceleration = dense.import_arrays(actual.numpy().astype(float))
    residual = dense.inverse_dynamics(reference_params, reference_state, acceleration)
    inertia = dense.inertia_matrix(reference_params, reference_state).numpy()
    scale = np.abs(inertia) @ np.abs(acceleration.numpy()[..., None])
    assert np.all(
        np.abs(residual.numpy()) <= np.finfo(dtype).eps * scale[..., 0] + 1e-9
    )

    method = LinearlyImplicitEuler()
    solver = recursive.integrator(method, dt=1e-4)
    reference = dense.integrator(method, dt=1e-4)
    if device != "cpu":
        status = recursive.status()
        graph = solver.capture(
            params, state, recursive.control(), steps=1, status=status
        )
    for _ in range(2):
        reference_state = reference.step(reference_params, reference_state)
        if device == "cpu":
            state = solver.step(params, state)
        else:
            graph.launch()
            status.raise_if_failed()
        np.testing.assert_allclose(
            state.v.numpy(),
            reference_state.v.numpy(),
            rtol=1e-5 if dtype == "float32" else 1e-7,
            atol=1e-6 if dtype == "float32" else 1e-9,
        )


@pytest.mark.parametrize("solver", ["dense", "recursive"])
def test_inertia_rank(device: str, solver: str) -> None:
    """Reject insufficient quadrature before a positive pivot can hide it.

    Args:
        device: Warp CPU or CUDA device.
        solver: Dense or recursive forward dynamics.
    """
    check_inertia_rank(
        lambda model: model.prepare(
            backend="warp",
            device=device,
            dtype="float32",
            num_worlds=2,
            forward_dynamics_solver=solver,
        )
    )


def test_projection_ancestry() -> None:
    """Skip the sibling's column while projecting the hinged tool on CPU."""
    model = mixed_tree()
    run = model.prepare(backend="warp", device="cpu", dtype="float64")
    work = api.allocate_workspace(run, "dynamics_terms")
    motion = work.groups[model].motion_workspace
    # The two trunk modes affect both branches. Only the tool needs the
    # noncontiguous third path, skipping the finger's deformation mode.
    np.testing.assert_array_equal(motion.active_velocity_dofs.numpy(), [0, 1, 3])
    params = run.parameters()
    state = run.state(params)
    terms = run.dynamics_terms(params, state, workspace=work)
    inertia = terms.inertia_matrix.numpy()[0]
    assert inertia[2, 3] == inertia[3, 2] == 0.0
    assert np.all(inertia[:2, 3] != 0.0)


def test_scalar_root_recovery() -> None:
    """Keep scalar root substitution exclusively in recover_block."""
    with pytest.raises(ValueError, match="cooperative group"):
        block_elimination.make_block_elimination_cuda(block_elimination.FUSED)


@pytest.mark.parametrize(
    ("order", "plane"), [(0, "xy"), (0, None), (1, None), (3, None), (6, None)]
)
def test_packed_branch_recovery(device: str, order: int, plane: str | None) -> None:
    """Compare interleaved scalar and cooperative branch recovery.

    Args:
        device: Warp CPU or CUDA device.
        order: Polynomial degree of the three rod links.
        plane: Use three planar or six spatial boundary components.
    """
    rigid = hinged_tree()
    trunk, left, right = (
        uniform_rod(name, 0.2, strain_plane=plane)
        for name in ("trunk", "left", "right")
    )
    components = (
        ("kappa_z", "sigma_x", "sigma_y")
        if plane
        else ("kappa_x", "kappa_y", "kappa_z", "sigma_x", "sigma_y", "sigma_z")
    )
    rod = (
        sm.ModelSpec(trunk)
        .attach(left, parent=trunk.tip)
        .attach(right, parent=trunk.tip)
        .build(
            spatial_discretization=sm.GVS.legendre(
                order=order,
                strain_components=components,
                quadrature=sm.GaussLegendre(points=order + 3),
            )
        )
    )
    run = ModelRuntime.from_models(
        [rigid, rod, rigid, rod, rod],
        backend="warp",
        device=device,
        dtype="float64",
        forward_dynamics_solver="recursive",
    )
    params = run.parameters()
    state = run.state(params)
    state[rigid].q.fill_(0.2)
    state[rigid].v.fill_(0.1)
    state[rod].v.fill_(0.03)
    state[rod].q.fill_(0.001)
    workspace = api.allocate_workspace(run, "forward_dynamics")
    if run.device.is_cuda:
        assert workspace._cuda_batch is not None
        assert (
            workspace.groups[
                rigid
            ].cuda_recursive_stages.elimination_config.threads_per_group
            == 1
        )
        assert (
            workspace.groups[
                rod
            ].cuda_recursive_stages.elimination_config.threads_per_group
            == 32
        )
    result = run.forward_dynamics(params, state, workspace=workspace)
    for model, ids in run.groups.items():
        dense = model.prepare(
            backend="warp",
            device=device,
            dtype="float64",
            num_worlds=len(ids),
            forward_dynamics_solver="dense",
        )
        physical = dense.parameters()
        local = dense.state(physical, q=state[model].q, v=state[model].v)
        expected = dense.forward_dynamics(physical, local).numpy()
        assert np.all(np.abs(expected[:, 0]) > 1e-8)
        np.testing.assert_allclose(
            result[model].numpy(), expected, atol=1e-8, rtol=1e-8
        )


@pytest.mark.parametrize(("planar", "small", "middle"), [(True, 3, 28), (False, 6, 25)])
def test_elimination_capacities(planar: bool, small: int, middle: int) -> None:
    """Keep all storage sizes for one boundary in the same CUDA module.

    Args:
        planar: Use the native planar boundary.
        small: Capacity equal to the boundary width.
        middle: Maximum local width with the augmented system fitting one warp.
    """
    config = replace(block_elimination.COOPERATIVE, is_planar=planar)
    widths = (1, small, small + 1, middle, middle + 1, 36, 37)
    kernels = [
        tree_batches.elimination_kernel(config, width, packed=True) for width in widths
    ]
    assert kernels[0] is kernels[1]
    assert kernels[2] is kernels[3]
    assert kernels[4] is kernels[5] is kernels[6]
    assert len({id(kernel) for kernel in kernels}) == 3
    assert all(kernel.module is kernels[0].module for kernel in kernels)
    assert config.scratch_size(36) == 0 < config.scratch_size(37)


@pytest.mark.parametrize("order", [0, 5])
def test_connected_storage_per_depth(device: str, order: int) -> None:
    """Size a trunk and its fork independently of a wide isolated sibling.

    Args:
        device: CUDA device executing the packed schedule.
        order: Polynomial degree of the isolated rod beside the trunk.
    """
    if device == "cpu":
        pytest.skip("CUDA elimination storage")
    base, sibling, trunk, left, right = (
        uniform_rod(name, 0.2) for name in ("base", "sibling", "trunk", "left", "right")
    )
    bending = sm.GVS.legendre(order=0, strain_components=("kappa_z",))
    model = (
        sm.ModelSpec(base, gravity=(0, -9.81, 0))
        .attach(sibling, parent=base.tip)
        .attach(trunk, parent=base.tip)
        .attach(left, parent=trunk.tip)
        .attach(right, parent=trunk.tip)
        .build(
            spatial_discretization={
                base: sm.GVS.rigid(),
                sibling: sm.GVS.legendre(
                    order=order, quadrature=sm.GaussLegendre(points=order + 5)
                ),
                trunk: bending,
                left: sm.GVS.legendre(order=1),
                right: bending,
            }
        )
    )
    run = ModelRuntime.from_models(
        [model, hinged_tree(), model],
        backend="warp",
        device=device,
        dtype="float64",
        forward_dynamics_solver="recursive",
    )
    work = api.allocate_workspace(run, "forward_dynamics")
    stages = work.groups[model].cuda_recursive_stages
    assert stages.blocks.max_block_widths == (1, 12)
    kernels = [
        kernel
        for kernel, _, _ in work._cuda_batch.launches
        if kernel.key.endswith("eliminate_packed_branches_cuda_kernel")
    ]
    assert kernels == [
        tree_batches.elimination_kernel(stages.elimination_config, width, packed=True)
        for width in (12, 1)
    ]
    params = run.parameters()
    state = run.state(params)
    state[model].q.fill_(0.001)
    state[model].v.fill_(0.01)
    actual = run.forward_dynamics(params, state, workspace=work)[model].numpy()
    terms = run.dynamics_terms(params, state)[model]
    force = sum(
        field.numpy()
        for field in (terms.coriolis_force, terms.gravity_force, terms.passive_force)
    )
    expected = np.linalg.solve(terms.inertia_matrix.numpy(), -force[..., None])[..., 0]
    np.testing.assert_allclose(actual, expected, atol=1e-8, rtol=1e-8)


@pytest.mark.parametrize("strided", [False, True])
def test_packed_branch_status(device: str, strided: bool) -> None:
    """Propagate competing child failures across two batches of 32 sources.

    Args:
        device: CUDA device executing packed elimination.
        strided: Supply a padded factor view to exercise general indexing.
    """
    if device == "cpu":
        pytest.skip("Packed CUDA branch scheduling")
    trunk = uniform_rod("trunk", 0.2)
    children = [uniform_rod(f"child{i}", 0.2) for i in range(34)]
    spec = sm.ModelSpec(trunk)
    for child in children:
        spec = spec.attach(child, parent=trunk.tip)
    bend = sm.GVS.legendre(order=0, strain_components=("kappa_z",))
    rod = spec.build(
        spatial_discretization={
            trunk: sm.GVS.legendre(
                order=0,
                strain_components=("kappa_y", "kappa_z"),
                quadrature=sm.GaussLegendre(points=33),
            ),
            **dict.fromkeys(children, bend),
        }
    )
    other = hinged_tree()
    run = ModelRuntime.from_models(
        [rod, other, rod, rod],
        backend="warp",
        device=device,
        dtype="float64",
        forward_dynamics_solver="recursive",
    )
    work = api.allocate_workspace(run, "forward_dynamics")
    group = work.groups[rod]
    # Child sources precede the mass sites. Check the two failures fall
    # on opposite sides of the warp boundary before exercising priority.
    start = group.factors.elimination_blocks.numpy()[0, 4]
    sources = group.factors.block_sources.numpy()
    np.testing.assert_array_equal(sources[start + np.array([0, 33]), 2], [1, 34])
    if strided:
        factors = group.factors
        worlds, dofs, width = factors.local_ldl_factors.shape
        padded = wp.empty((worlds, dofs, width + 1), dtype=wp.float64, device=device)
        factors.local_ldl_factors = padded[:, :, :width]
        work = replace(work, _cuda_batch=bind_cuda_trees(list(work.groups.values())))
    packed = any(
        kernel.key.endswith("eliminate_packed_branches_cuda_kernel")
        for kernel, _, _ in work._cuda_batch.launches
    )
    assert packed == (not strided)
    params = run.parameters()
    state = run.state(params)
    state[rod].q.fill_(0.01)
    expected = run.forward_dynamics(params, state)[rod].numpy()
    edited = params.at[rod][children[0]].set(
        density=run.import_arrays(np.array([1000.0, 0.0, 0.0]))
    )
    edited = edited.at[rod][children[33]].set(
        density=run.import_arrays(np.array([1000.0, 1000.0, -1.0]))
    )
    failed, status = run.forward_dynamics(
        edited, state, workspace=work, errors="return"
    )
    np.testing.assert_array_equal(
        status.code.numpy(), [0, 0, StatusCode.SINGULAR, StatusCode.INVALID_INPUT]
    )
    np.testing.assert_array_equal(
        group.cuda_recursive_stages.block_status_codes.numpy()[0],
        [0, StatusCode.SINGULAR, StatusCode.INVALID_INPUT],
    )
    assert np.isnan(failed[rod].numpy()[1:]).all()
    recovered = run.forward_dynamics(params, state, workspace=work)
    np.testing.assert_allclose(recovered[rod].numpy(), expected, atol=1e-10, rtol=1e-10)


def test_independent_root_blocks(device: str) -> None:
    """Project a scalar and a wider block on opposite branches of a fixed base.

    Args:
        device: Warp CPU or CUDA device.
    """
    base, left, right = (uniform_rod(name, 0.2) for name in ("base", "left", "right"))
    model = (
        sm.ModelSpec(base, gravity=(0, -9.81, 0))
        .attach(left, parent=base.tip)
        .attach(right, parent=base.tip)
        .build(
            spatial_discretization={
                base: sm.GVS.rigid(),
                left: sm.GVS.legendre(order=0, strain_components=("kappa_z",)),
                right: sm.GVS.legendre(order=1, strain_components=("kappa_z",)),
            }
        )
    )
    run = model.prepare(
        backend="warp",
        device=device,
        dtype="float64",
        forward_dynamics_solver="recursive",
    )
    params = run.parameters()
    state = run.state(
        params,
        q=run.import_arrays(np.array([[0.02, -0.03, 0.06]])),
        v=run.import_arrays(np.array([[0.15, 0.2, -0.1]])),
    )
    work = api.allocate_workspace(run, "forward_dynamics")
    group = work.groups[model]
    np.testing.assert_array_equal(
        group.factors.elimination_blocks.numpy()[:, 2], [-1, -1]
    )
    if run.device.is_cuda:
        sites = group.cuda_recursive_stages.projected_sites
        assert group.cuda_recursive_stages.independent_entries is not None
        assert sites.momentum.size == 0
        assert sites.inertia.shape[0] == np.count_nonzero(
            sites.ranges.numpy()[:, 1] == 2
        )
    terms = run.dynamics_terms(params, state)
    inertia = terms.inertia_matrix.numpy()[0]
    np.testing.assert_array_equal(inertia[0, 1:], 0.0)
    force = (
        terms.coriolis_force.numpy()
        + terms.gravity_force.numpy()
        + terms.passive_force.numpy()
    )
    expected = np.linalg.solve(inertia, -force[0])
    actual = run.forward_dynamics(params, state, workspace=work)
    np.testing.assert_allclose(actual.numpy()[0], expected, rtol=1e-9, atol=1e-9)


def test_independent_sibling_of_coupled_branch(device: str) -> None:
    """Check a direct solve alongside elimination and recovery in the same tree.

    Args:
        device: Warp CPU or CUDA device.
    """
    base, left, right, tip = (
        uniform_rod(name, 0.2) for name in ("base", "left", "right", "tip")
    )
    bending = sm.GVS.legendre(order=0, strain_components=("kappa_z",))
    model = (
        sm.ModelSpec(base, gravity=(0, -9.81, 0))
        .attach(left, parent=base.tip)
        .attach(right, parent=base.tip)
        .attach(tip, parent=right.tip)
        .build(
            spatial_discretization={
                base: sm.GVS.rigid(),
                left: bending,
                right: bending,
                tip: bending,
            }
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
    state = run.state(
        params, q=run.import_arrays(np.arange(9, dtype=np.float64).reshape(3, 3) * 0.01)
    )
    work = api.allocate_workspace(run, "forward_dynamics")
    if run.device.is_cuda:
        stages = work.groups[model].cuda_recursive_stages
        assert stages.panels.size == 1
        assert stages.blocks.nodes.size == 2
    terms = run.dynamics_terms(params, state)
    force = (
        terms.coriolis_force.numpy()
        + terms.gravity_force.numpy()
        + terms.passive_force.numpy()
    )
    expected = np.linalg.solve(terms.inertia_matrix.numpy(), -force[..., None])[..., 0]
    actual = run.forward_dynamics(params, state, workspace=work)
    np.testing.assert_allclose(actual.numpy(), expected, rtol=1e-9, atol=1e-9)
