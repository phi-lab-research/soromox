"""Native mechanics on the CPU and each available GPU."""

from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest
import warp as wp

from soromox import ModelRuntime
from soromox import model as sm
from soromox.execution.warp import api
from soromox.execution.warp.actuation import queries as actuation
from soromox.execution.warp.mechanics import kernels, recursive
from soromox.execution.warp.mechanics import workspace as mechanics_workspace
from soromox.execution.warp.mechanics.kernels.cuda.assembly import (
    export_terms_cuda_kernel,
)
from soromox.execution.warp.mechanics.kernels.cuda.motion import (
    compose_terminal_motion_cuda_kernel,
)
from soromox.execution.warp.mechanics.kernels.operands import (
    validate_float32_output_kernel,
)
from soromox.execution.warp.status import _record_kernel
from tests.cases.mechanisms import compliant_arm, filtered_flexor, uniform_rod
from tests.cases.references import pinned_rod_inertia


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
            params,
            x,
            external_force=shared[:2].reshape((1, 2)),
            out=shared[1:].reshape((1, 2)),
        )
    with pytest.raises(ValueError, match="Workspace"):
        run.inertia_matrix(params, x, workspace=workspace)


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


@pytest.mark.parametrize(
    "name", ["dynamics_terms", "inverse_dynamics", "forward_dynamics"]
)
def test_mechanics_launches(device: str, name: str) -> None:
    """Count mechanical launches separately from data transfers and diagnostics.

    Args:
        device: CPU or CUDA device.
        name: Operation requiring all four terms in the same pass.
    """
    arm = compliant_arm().build()
    rod = filtered_flexor().build(spatial_discretization=sm.GVS.legendre(order=0))
    run = ModelRuntime.from_models(
        [arm, rod, arm],
        backend="warp",
        device=device,
        num_threads=1 if device == "cpu" else None,
    )
    params = run.parameters()
    state = run.state(params)
    work = api.allocate_workspace(run, name, fused=name == "forward_dynamics")
    out = api.allocate_output(run, name)
    status = run.status()
    options = {}
    if name == "inverse_dynamics":
        options["acceleration"] = {model: state[model].v for model in run.groups}
    query = run.query(name)
    scratch = [(g.packed_params.ptr, g.result.ptr) for g in work.groups.values()]
    for invocation in range(2):
        with patch.object(wp, "launch", wraps=wp.launch) as launches:
            value, diagnostics = query(
                params,
                state,
                workspace=work,
                out=out,
                status=status,
                errors="return",
                **options,
            )
        diagnostics.raise_if_failed()
        assert value is out and diagnostics is status
        assert scratch == [
            (g.packed_params.ptr, g.result.ptr) for g in work.groups.values()
        ]
        auxiliary = (
            actuation.evaluate_actuation_kernel,
            actuation.project_actuation_kernel,
            kernels.pack_operands_kernel,
            validate_float32_output_kernel,
            kernels.cast_output_kernel,
            kernels.scatter_status_codes_kernel,
            _record_kernel,
        )
        evaluations = []
        for call in launches.call_args_list:
            kernel = call.args[0] if call.args else call.kwargs["kernel"]
            if kernel not in auxiliary:
                assert call.kwargs["block_dim"] == 32
                evaluations.append((kernel, call.kwargs["dim"]))
        if name != "forward_dynamics" and invocation:
            # The actuated forward solve receives a new projected force buffer.
            assert not evaluations
            continue
        if run.device.is_cuda and name == "dynamics_terms":
            stages = work.groups[rod].cuda_dense_stages
            assert stages is not None
            assert evaluations == [
                (kernels.evaluate_mechanics_kernel, 2),
                (kernels.evaluate_increments_cuda_kernel, stages.valid.shape),
                (kernels.compose_motion_cuda_kernel, 1),
                (
                    kernels.compose_motion_columns_cuda_kernel,
                    (1, rod.num_generalized_velocities),
                ),
                (
                    compose_terminal_motion_cuda_kernel,
                    (
                        work.groups[rod].motion_workspace.terminal_nodes.size,
                        rod.num_generalized_velocities + 1,
                        1,
                    ),
                ),
                (kernels.project_sites_cuda_kernel, stages.sites.loads.shape[:2]),
                (kernels.assemble_terms_cuda_kernel, (stages.assembly_size, 1)),
                (export_terms_cuda_kernel, 32),
            ]
            continue
        expected = (
            recursive.generalized_effort_kernel
            if name == "inverse_dynamics"
            else kernels.evaluate_mechanics_kernel
        )
        assert evaluations == [
            (expected, 2),
            (expected, 1),
        ]


def test_bound_workspace_reuse(device: str) -> None:
    """Reuse scratch and pack once while observing new parameter buffers.

    Args:
        device: CPU or CUDA device.
    """
    model = compliant_arm().build()
    runtime = model.prepare(backend="warp", device=device, num_worlds=2)
    params = runtime.parameters()
    state = runtime.state(params)
    query = runtime.query("forward_dynamics")
    link = model.spec.links[-1]
    edited = params.at[link].set(
        mass=wp.array([0.8, 1.2], dtype=wp.float32, device=device)
    )
    with patch(
        "soromox.execution.warp.mechanics.workspace._allocate_workspace",
        wraps=mechanics_workspace._allocate_workspace,
    ) as allocate:
        original = query(params, state)
        saved = original.numpy().copy()
        with patch.object(wp, "launch", wraps=wp.launch) as launches:
            changed = query(edited, state)
    assert allocate.call_count == 1
    assert (
        sum(
            c.args[0] is kernels.pack_operands_kernel
            for c in launches.call_args_list
            if c.args
        )
        == 1
    )
    assert original.ptr != changed.ptr
    np.testing.assert_array_equal(original.numpy(), saved)
    np.testing.assert_allclose(changed.numpy()[0], saved[0])
    assert changed.numpy()[1, 1] > saved[1, 1]


def test_rigid_inertia_cache_per_world(device: str) -> None:
    """Reuse the composite inertia until a physical field changes.

    Args:
        device: Target device.
    """
    link = uniform_rod("beam", 0.2)
    model = sm.ModelSpec(
        link, root_joint=sm.JointSpec.revolute("roll", axis=(0, 0, 1))
    ).build(spatial_discretization=sm.GVS.rigid())
    run = model.prepare(backend="warp", device=device, dtype="float64", num_worlds=2)
    params = (
        run.parameters().at[link].set(length=run.import_arrays(np.array([0.2, 0.3])))
    )
    state = run.state(params)
    workspace = api.allocate_workspace(run, "inertia_matrix")
    for lengths in ([0.2, 0.3], [0.2, 0.3], [0.4, 0.3], [0.4, 0.1], [0.2, 0.3]):
        params[link].length.assign(np.asarray(lengths))
        value = run.inertia_matrix(params, state, workspace=workspace)
        np.testing.assert_allclose(
            value.numpy()[:, 0, 0],
            pinned_rod_inertia(np.asarray(lengths)),
            rtol=1.0e-10,
        )


@pytest.mark.parametrize("solver", ["dense", "recursive"])
def test_rigid_tool_inertia_after_length_edits(device: str, solver: str) -> None:
    """Refresh a rigid rod attached to a variable strain link on repeated solves.

    Args:
        device: Warp device alias.
        solver: Forward method using the updated aggregate.
    """
    beam, tool = uniform_rod("beam", 0.2), uniform_rod("tool", 0.1)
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
    group = work.groups[model]
    if device == "cpu":
        assert group.cuda_dense_stages is group.cuda_recursive_stages is None
    elif solver == "dense":
        assert group.cuda_dense_stages.sites.loads.shape[0] == 6
    else:
        sites = group.cuda_recursive_stages.projected_sites
        assert sites.ranges.shape == (6,)
        assert sites.inertia.shape[0] == 6
        assert sites.stress.shape == sites.weights.shape == (5, 1)
        # The root has no parent coupling.
        assert sites.momentum.shape[0] == 0
        assert sites.active_columns.size == 2 * sites.ranges.shape[0]
    for length in (0.1, 0.25, 0.1):
        params[tool].length.fill_(length)
        terms = run.dynamics_terms(params, state)
        expected = np.linalg.solve(
            terms.inertia_matrix.numpy()[0], -terms.gravity_force.numpy()[0]
        )
        actual = run.forward_dynamics(params, state, workspace=work)
        np.testing.assert_allclose(actual.numpy()[0], expected, rtol=1e-10)


def test_site_cache_strides(device: str) -> None:
    """Check the physical stride used by the inner loop on each device.

    Args:
        device: Warp device alias.
    """
    values = mechanics_workspace._allocate_site_cache(
        5, 3, wp.float64, wp.get_device(device)
    )
    assert values.shape == (5, 3)
    assert values.strides == ((8, 40) if device == "cpu" else (24, 8))


def test_bound_cpu_terms_refresh() -> None:
    """Observe edits and bind new storage before reusing CPU launch commands."""
    model = compliant_arm().build()
    run = model.prepare(backend="warp", device="cpu", num_worlds=2)
    params = run.parameters()
    state = run.state(params)
    status = run.status()
    out = api.allocate_output(run, "dynamics_terms")
    run.dynamics_terms(params, state, out=out, status=status)
    initial = out.gravity_force.numpy().copy()
    state.q.fill_(0.42)
    edited = params.at[model.spec.links[-1]].set(
        mass=wp.array([0.6, 0.8], dtype=wp.float32, device="cpu")
    )
    run.dynamics_terms(edited, state, out=out, status=status)
    expected = run.dynamics_terms(edited, state)
    assert not np.allclose(initial, out.gravity_force.numpy())
    np.testing.assert_array_equal(
        out.gravity_force.numpy(), expected.gravity_force.numpy()
    )
    new = api.allocate_output(run, "dynamics_terms")
    run.dynamics_terms(params, run.state(params), out=new, status=status)
    np.testing.assert_array_equal(new.gravity_force.numpy(), initial)
    np.testing.assert_array_equal(
        out.gravity_force.numpy(), expected.gravity_force.numpy()
    )
