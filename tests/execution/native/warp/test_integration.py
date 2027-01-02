"""Warp integration tests."""

import gc
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest
import warp as wp

import soromox as smx
from soromox import model as sm
from soromox.execution.status import OPERATION_IDS, StatusCode
from soromox.execution.warp.integration import fixed
from soromox.execution.warp.integration.cuda import partitioned, runge_kutta
from soromox.execution.warp.integration.cuda.state_updates import (
    StateUpdate,
    state_update_thread_count,
)
from soromox.execution.warp.mechanics import queries, workspace
from soromox.execution.warp.scheduling.cuda.ranges import lanes_per_world
from tests.cases.mechanisms import (
    bending_rod,
    filtered_flexor,
    mixed_rod_tree,
    uniform_rod,
)
from tests.execution.integration_cases import (
    IMPLICIT_CASES,
    check_custom_method,
    check_linearly_implicit_euler,
    check_steps,
    coupled_joints,
    coupled_tree,
    rotor,
)


@pytest.mark.parametrize("solver", ["dense", "recursive"])
def test_fixed_steps(device: str, solver: str) -> None:
    """Check repeated launches and rollback.

    Args:
        device: CPU or CUDA.
        solver: Forward method used at each integration stage.
    """
    run = rotor().prepare(
        backend="warp",
        device=device,
        num_worlds=2,
        dtype="float64",
        forward_dynamics_solver=solver,
    )
    check_steps(
        run, lambda x: wp.array(x, dtype=wp.float64, device=device), lambda x: x.numpy()
    )


@pytest.mark.parametrize(
    "method, count",
    [(smx.RK4(), 4), (smx.SemiImplicitEuler(), 1), (smx.LinearlyImplicitEuler(), 1)],
)
def test_stage_storage(device: str, method: smx.IntegrationMethod, count: int) -> None:
    """Check that a longer rollout reuses trial states and physical tables.

    Args:
        device: CPU or CUDA device.
        method: Explicit or partitioned method.
        count: Required rate and trial slots.
    """
    runtime = rotor().prepare(backend="warp", device=device, num_worlds=2)
    solver = runtime.integrator(method, dt=0.0001)
    params = runtime.parameters()
    state = runtime.state(
        params, actuator_state=wp.array([[0.25]], dtype=wp.float32, device=device)
    )
    control = runtime.control(motor=wp.array([[1.0]], dtype=wp.float32, device=device))
    solver.rollout(params, state, control, duration=0.0001)

    def stage_storage() -> fixed._StepStorage:
        """Read the current binding after each rollout.

        Returns:
            Integration scratch for the first range of worlds.
        """
        binding = (
            solver._scratch.cpu_bindings[True]
            if runtime.device.is_cpu
            else solver._scratch.binding
        )
        return binding.rollout.sequences[0].scratch

    storage = stage_storage()
    assert len(storage.stages) == count
    assert len(storage.trials) == count - int(device != "cpu")
    assert len({s.acceleration.ptr for s in storage.stages}) == count
    assert all(s.acceleration.dtype == wp.float64 for s in storage.stages)
    assert len({s.q.ptr for s in storage.trials}) == len(storage.trials)
    counts = []
    for duration in (0.0001, 0.0008):
        with patch.object(wp, "empty_like", wraps=wp.empty_like) as allocations:
            result = solver.rollout(params, state, control, duration=duration)
        assert stage_storage() is storage
        counts.append(allocations.call_count)
        assert result.continuation.state.v.numpy()[0, 0] > 0.0
    assert counts[0] == counts[1]


@pytest.mark.parametrize("order", [0, 1])
def test_prepared_rod(device: str, order: int) -> None:
    """Compare repeated rollouts with fresh steps on a tendon driven rod.

    Args:
        device: CPU or CUDA device.
        order: Polynomial order of the active bending component.
    """
    model = filtered_flexor().build(
        spatial_discretization=sm.GVS.legendre(
            order=order, strain_components=("kappa_z",)
        )
    )
    run = model.prepare(backend="warp", device=device, num_worlds=2, dtype="float64")
    link = model.spec.root
    motor = model.spec.actuators[0]
    solver = run.integrator(smx.RK4(), dt=0.0001)
    params = run.parameters()
    state = run.state(params)
    control = run.control(flexor=wp.array([[1.0]], dtype=wp.float64, device=device))
    first = solver.rollout(params, state, control, duration=0.0003, save_at=[0, 0.0002])
    before = first.state.v.numpy().copy()
    endpoint = first.continuation.state.v.numpy().copy()
    edited = params.at[link].set(
        length=wp.array([0.17, 0.22], dtype=wp.float64, device=device)
    )
    commands = control.at[motor].set(
        u=wp.array([[2.0], [0.5]], dtype=wp.float64, device=device)
    )
    initial = run.state(
        edited, q=wp.array([[0.03] * (order + 1)], dtype=wp.float64, device=device)
    )
    for p, u in ((edited, commands), (edited, commands), (params, control)):
        # A compatible rollout should use only its previously typed launches.
        with patch.object(wp, "launch", side_effect=AssertionError):
            result = solver.rollout(
                p, initial, u, duration=0.0004, save_at=[0.0001, 0.0004]
            )
        current = initial
        for i in range(4):
            current = solver.step(p, current, u)
            if i in (0, 3):
                np.testing.assert_allclose(
                    result.state.v.numpy()[:, i // 3], current.v.numpy(), atol=1e-12
                )
        for name in ("q", "v", "time", "actuator_state"):
            np.testing.assert_allclose(
                getattr(result.continuation.state, name).numpy(),
                getattr(current, name).numpy(),
                atol=1e-12,
            )
        edited[link].length.fill_(0.19)
        commands[motor].u.fill_(1.4)
    np.testing.assert_array_equal(first.state.v.numpy(), before)
    np.testing.assert_array_equal(first.continuation.state.v.numpy(), endpoint)
    np.testing.assert_allclose(first.times.numpy(), [[0, 0.0002], [0, 0.0002]])


def test_restart_and_recovery(device: str) -> None:
    """Reset failure codes for new calls and propagate a failed continuation.

    Args:
        device: CPU or CUDA device.
    """
    run = rotor().prepare(backend="warp", device=device, num_worlds=2)
    params = run.parameters()
    state = run.state(params)
    solver = run.integrator(smx.SemiImplicitEuler(), dt=0.0001)
    control = run.control(
        motor=wp.array([[1.0], [np.nan]], dtype=wp.float32, device=device)
    )
    first, failure = solver.rollout(
        params, state, control, duration=0.0003, errors="return"
    )
    control[run.models[0].spec.actuators[0]].u.fill_(2.0)
    resumed, status = solver.resume(
        first.continuation, params, control, duration=0.0002, errors="return"
    )
    assert status.code.numpy()[1] != 0
    np.testing.assert_allclose(resumed.times.numpy()[:, 0], [0.0005, 0])
    recovered = solver.rollout(params, state, control, duration=0.0004, save_dt=0.0002)
    np.testing.assert_allclose(recovered.times.numpy()[:, -1], 0.0004)
    np.testing.assert_array_equal(recovered.continuation.valid.numpy(), [True, True])
    np.testing.assert_array_equal(first.continuation.valid.numpy(), [True, False])
    assert failure.code.numpy()[1] != 0
    assert np.all(recovered.continuation.state.v.numpy() > 0)
    passive = solver.rollout(params, state, duration=0.0004)
    np.testing.assert_array_equal(passive.continuation.state.v.numpy(), 0.0)


def test_stream_rebind(device: str) -> None:
    """Exercise a different Warp stream with the same integrator.

    Args:
        device: CPU or CUDA device.
    """
    if not wp.get_device(device).is_cuda:
        pytest.skip("CUDA streams require a GPU")
    run = rotor().prepare(backend="warp", device=device, num_worlds=2)
    params = run.parameters()
    solver = run.integrator(smx.RK4(), dt=0.0001)
    state = run.state(params)
    control = run.control(motor=wp.array([[1.0]], dtype=wp.float32, device=device))
    expected = solver.rollout(params, state, control, duration=0.0003)
    original = solver._scratch.binding.rollout
    with wp.ScopedStream(wp.Stream(device)):
        actual = solver.rollout(params, state, control, duration=0.0003)
        assert solver._scratch.binding.rollout is not original
    np.testing.assert_allclose(actual.state.q.numpy(), expected.state.q.numpy())


def test_grouped_rollout(device: str) -> None:
    """Keep model groups and global status rows aligned through repeated steps.

    Args:
        device: CPU or CUDA device.
    """
    a = rotor()
    b = filtered_flexor().build(
        spatial_discretization=sm.GVS.legendre(order=1, strain_components=("kappa_z",))
    )
    run = smx.ModelRuntime.from_models([a, b, a], backend="warp", device=device)
    params = run.parameters()
    state = run.state(params)
    solver = run.integrator(smx.RK4(), dt=0.0001)
    drive = a.spec.actuators[0]
    control = (
        run.control()
        .at[a][drive]
        .set(u=wp.array([[1.0], [np.nan]], dtype=wp.float32, device=device))
    )
    control[b][b.spec.actuators[0]].u.fill_(0.4)
    output, status = solver.rollout(
        params, state, control, duration=0.0003, errors="return"
    )
    np.testing.assert_array_equal(status.code.numpy() != 0, [False, False, True])
    np.testing.assert_allclose(output.times[a][:, 0].numpy(), [0.0003, 0])
    np.testing.assert_allclose(output.times[b].numpy(), 0.0003)
    control[a][drive].u.fill_(1.0)
    fresh = solver.rollout(params, state, control, duration=0.0003)
    for _ in range(3):
        state = solver.step(params, state, control)
    for model in (a, b):
        np.testing.assert_allclose(
            fresh.continuation.state[model].v.numpy(), state[model].v.numpy(), atol=1e-9
        )


@pytest.mark.parametrize(
    "method, solver",
    [
        (smx.RK4(), "dense"),
        (smx.SemiImplicitEuler(), "recursive"),
        (smx.LinearlyImplicitEuler(), "recursive"),
    ],
)
def test_packed_rollout(
    device: str, method: smx.IntegrationMethod, solver: str
) -> None:
    """Compare interleaved rod histories with independent model runs.

    Args:
        device: CPU or CUDA device.
        method: Integration method for both layouts.
        solver: Forward dynamics solver for the stage evaluations.
    """
    basis = sm.GVS.legendre(order=1, strain_components=("kappa_z",))
    a, b = (filtered_flexor().build(spatial_discretization=basis) for _ in range(2))
    other = rotor()
    options = {
        "backend": "warp",
        "device": device,
        "dtype": "float64",
        "forward_dynamics_solver": solver,
    }
    run = smx.ModelRuntime.from_models([a, b, a, other, b], **options)
    dt = 0.0001
    integrator = run.integrator(method, dt=dt)
    params = run.parameters()
    state = run.state(params)
    drive = b.spec.actuators[0]
    control = (
        run.control()
        .at[b][drive]
        .set(u=wp.array([[np.nan], [0.8]], dtype=wp.float64, device=device))
    )
    control[a][a.spec.actuators[0]].u.fill_(0.6)
    with patch.object(
        fixed, "allocate_step_storage", wraps=fixed.allocate_step_storage
    ) as allocate:
        failed, failure = integrator.rollout(
            params, state, control, duration=3 * dt, errors="return"
        )
        # Global row 1 is packed into row 2, between the two models.
        control[b][drive].u.fill_(1.2)
        resumed, status = integrator.resume(
            failed.continuation, params, control, duration=2 * dt, errors="return"
        )
        lengths = wp.array([0.17, 0.22], dtype=wp.float64, device=device)
        edited = params.at[b][b.spec.root].set(length=lengths)
        schedule = {"duration": 4 * dt, "save_at": [0, dt, 3 * dt]}
        fresh = integrator.rollout(edited, state, control, **schedule)
        # CUDA schedules both layouts together. CPU workers split the rod rows.
        expected = min(4, run.num_threads or 1) + 1 if device == "cpu" else 1
        assert allocate.call_count == expected
    truncated = replace(failed.continuation, valid=failed.continuation.valid[:2])
    with pytest.raises(ValueError, match="one continuation flag per world"):
        integrator.resume(truncated, params, control, duration=dt)
    for diagnostics in (failure, status):
        np.testing.assert_array_equal(
            diagnostics.code.numpy() != 0, [False, True, False, False, False]
        )
        np.testing.assert_array_equal(diagnostics.world_id.numpy(), np.arange(5))
    np.testing.assert_array_equal(
        failed.continuation.valid.numpy(), [True, False, True, True, True]
    )
    np.testing.assert_allclose(resumed.times[b].numpy()[:, 0], [0, 5 * dt])
    np.testing.assert_allclose(resumed.times[a].numpy()[:, 0], 5 * dt)
    np.testing.assert_allclose(resumed.times[other].numpy(), 5 * dt)
    np.testing.assert_array_equal(
        fresh.continuation.valid.numpy(), np.ones(5, dtype=bool)
    )
    for model, rows in run.groups.items():
        local = model.prepare(num_worlds=len(rows), **options)
        physical = local.parameters()
        if model is b:
            physical = physical.at[b.spec.root].set(length=lengths)
        actuator = model.spec.actuators[0]
        commands = local.control().at[actuator].set(u=control[model][actuator].u)
        reference = local.integrator(method, dt=dt).rollout(
            physical, local.state(physical), commands, **schedule
        )
        np.testing.assert_allclose(fresh.times[model].numpy(), reference.times.numpy())
        for actual, expected in (
            (fresh.state[model], reference.state),
            (fresh.continuation.state[model], reference.continuation.state),
        ):
            for name in ("q", "v", "time", "actuator_state"):
                np.testing.assert_allclose(
                    getattr(actual, name).numpy(),
                    getattr(expected, name).numpy(),
                    atol=1e-12,
                )
    np.testing.assert_allclose(failed.times[b].numpy()[:, 0], [0, 3 * dt])
    np.testing.assert_allclose(failed.continuation.state[a].time.numpy(), 3 * dt)


def test_custom_method(device: str) -> None:
    """Exercise custom formulas with independent Warp stage storage.

    Args:
        device: CPU or CUDA device.
    """
    run = rotor().prepare(backend="warp", device=device, num_worlds=2, dtype="float64")
    check_custom_method(
        run, lambda x: wp.array(x, dtype=wp.float64, device=device), lambda x: x.numpy()
    )


@pytest.mark.parametrize("solver", ["dense", "recursive"])
@pytest.mark.parametrize("case", IMPLICIT_CASES)
def test_linearly_implicit_euler(device: str, solver: str, case: str) -> None:
    """Check passive integration, retraction, and step sensitivities.

    Args:
        device: Warp device.
        solver: Factorization used for the effective inertia.
        case: Mechanism or analytical reference to check.
    """
    check_linearly_implicit_euler("warp", device, solver, case, lambda x: x.numpy())


@pytest.mark.parametrize("coupled", [False, True])
def test_implicit_workspace(device: str, coupled: bool) -> None:
    """Alternate instantaneous and implicit solves without allocating new buffers.

    Args:
        device: CPU or CUDA device.
        coupled: Whether to require a reduced impedance solve.
    """
    model = coupled_joints() if coupled else coupled_tree(coupled=False)
    run = model.prepare(
        backend="warp",
        device=device,
        num_worlds=3,
        num_threads=2 if device == "cpu" else None,
        dtype="float64",
        forward_dynamics_solver="recursive",
    )
    params = run.parameters()
    state = run.state(params)
    ordinary = run.forward_dynamics(params, state).numpy()
    explicit = run.integrator(smx.SemiImplicitEuler(), dt=0.001)
    implicit = run.integrator(smx.LinearlyImplicitEuler(), dt=0.001)
    expected = implicit.step(params, state).v.numpy()
    private = implicit._scratch.mechanics_workspace
    assert (private.groups[model].impedance_workspace is not None) == coupled
    with pytest.raises(ValueError, match="Workspace"):
        run.forward_dynamics(params, state, workspace=private)
    with (
        patch.object(workspace, "_allocate_workspace", side_effect=AssertionError),
        patch.object(
            queries, "_launch_worlds", wraps=queries._launch_worlds
        ) as launches,
    ):
        for _ in range(2):
            np.testing.assert_allclose(
                run.forward_dynamics(params, state).numpy(), ordinary
            )
            np.testing.assert_allclose(
                explicit.step(params, state).v.numpy(), 0.001 * ordinary
            )
            np.testing.assert_allclose(implicit.step(params, state).v.numpy(), expected)
        assert sum(
            call.args[3] is queries.solve_impedance_efforts_cuda_kernel
            for call in launches.call_args_list
        ) == (2 if coupled and device != "cpu" else 0)
        assert sum(
            call.args[3] is queries.forward_dynamics_with_impedance_cpu_kernel
            for call in launches.call_args_list
        ) == (2 if coupled and device == "cpu" else 0)


@pytest.mark.parametrize("pinned", [False, True])
def test_working_precision(device: str, pinned: bool) -> None:
    """Compare higher order states with an independent dense FP64 integration.

    Args:
        device: Warp CPU or CUDA device.
        pinned: Constrain the rod tip to the world.
    """
    beam = uniform_rod("beam", 0.2)
    spec = sm.ModelSpec(beam, root_joint=sm.JointSpec.free())
    if pinned:
        spec = spec.constrain(
            "pin",
            sm.world_frame.offset(sm.Transform(xyz=(0.2, 0.0, 0.0))),
            beam.tip,
            kind="point",
        )
    model = spec.build(
        spatial_discretization=sm.GVS.legendre(
            order=5, quadrature=sm.GaussLegendre(points=7)
        )
    )
    run, reference = (
        model.prepare(
            backend="warp",
            device=device,
            dtype=dtype,
            num_worlds=3,
            forward_dynamics_solver=solver,
        )
        for dtype, solver in (("float32", "recursive"), ("float64", "dense"))
    )
    params = run.parameters()
    exact = reference.parameters()
    for key, field in params._leaves.items():
        exact._leaves[key].assign(field.numpy().astype(float))
    state = run.state(params)
    rng = np.random.default_rng(392)
    if not pinned:
        q = state.q.numpy().copy()
        q[:, 7:] = rng.normal(0, 0.001, q[:, 7:].shape)
        state.q.assign(q)
    v = rng.normal(0, 0.03, state.v.shape).astype("f")
    if pinned:
        v[:, :6] = 0.0
    state.v.assign(v)
    initial = reference.state(
        exact,
        q=reference.import_arrays(state.q.numpy().astype(float)),
        v=reference.import_arrays(v.astype(float)),
    )
    out = wp.empty(v.shape, dtype=wp.float64, device=device)
    run.forward_dynamics(params, state, out=out)
    assert run.forward_dynamics(params, state).dtype == wp.float32
    np.testing.assert_allclose(
        out.numpy(),
        reference.forward_dynamics(exact, initial).numpy(),
        rtol=1e-7,
        atol=1e-6,
    )
    solver = run.integrator(smx.LinearlyImplicitEuler(), dt=1e-4)
    trajectory = solver.rollout(params, state, duration=0.01, save_at=[0.0, 0.005])
    expected = reference.integrator(
        smx.LinearlyImplicitEuler(), dt=1e-4, projection_tolerance=3e-5
    ).rollout(exact, initial, duration=0.01)
    final = trajectory.continuation.state
    for data in (trajectory.state, final):
        assert all(field.dtype == wp.float32 for field in data._leaves.values())
    assert trajectory.times.dtype == wp.float32
    target = expected.continuation.state.v.numpy()
    relative = np.linalg.norm(final.v.numpy() - target, axis=1) / np.linalg.norm(
        target, axis=1
    )
    assert np.max(relative) < 5e-7
    restart = solver.resume(trajectory.continuation, params, duration=0.0002)
    if device != "cpu":
        status = run.status()
        graph = solver.capture(params, final, run.control(), steps=2, status=status)
        assert graph.launch() is final
        status.raise_if_failed()
        np.testing.assert_allclose(
            final.v.numpy(), restart.continuation.state.v.numpy(), rtol=1e-6, atol=1e-7
        )


def test_packed_working_state(device: str) -> None:
    """Keep interleaved models and actuator state in sync during replay.

    Args:
        device: Warp CPU or CUDA device.
    """
    a, b = rotor(), rotor()
    run = smx.ModelRuntime.from_models(
        [a, b, a], backend="warp", device=device, dtype="float32"
    )
    params = run.parameters()
    state = run.state(params)
    control = run.control()
    solver = run.integrator(smx.RK4(), dt=1e-4)
    if device != "cpu":
        status = run.status()
        graph = solver.capture(params, state, control, steps=3, status=status)
    for value in (0.25, 0.75):
        control[a][a.spec.actuators[0]].u.fill_(value)
        params[b][b.spec.actuators[0]].gear.fill_(value)
        result = solver.rollout(params, state, control, duration=3e-4)
        end = result.continuation.state
        assert end[a].actuator_state.numpy()[0, 0] > 0
        if device != "cpu":
            graph.launch()
            status.raise_if_failed()
            for key, field in end._leaves.items():
                np.testing.assert_allclose(
                    state._leaves[key].numpy(), field.numpy(), atol=1e-8
                )
        else:
            state = end


@pytest.mark.parametrize("solver", ["dense", "recursive"])
@pytest.mark.parametrize(
    "method", [smx.SemiImplicitEuler(), smx.LinearlyImplicitEuler(), smx.RK4()]
)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_mixed_layout_steps(
    device: str, solver: str, method: smx.IntegrationMethod, dtype: str
) -> None:
    """Compare different widths and branch depths in an interleaved rollout.

    Args:
        device: Warp CPU or CUDA device.
        solver: Inertia solver to exercise.
        method: Explicit or implicit treatment of passive loads.
        dtype: Public state precision.
    """
    rod = bending_rod(rolling=False, order=2, plane=None)
    tree = mixed_rod_tree()
    planar = bending_rod(rolling=False)
    options = {
        "backend": "warp",
        "device": device,
        "dtype": dtype,
        "forward_dynamics_solver": solver,
    }
    second = bending_rod(rolling=False, order=2, plane=None)
    run = smx.ModelRuntime.from_models(
        [tree, rod, planar, tree, second, tree, rod], **options
    )
    dt = 1e-5
    params = run.parameters()
    state = run.state(params)
    solver_instance = run.integrator(method, dt=dt)

    def rollout() -> tuple:
        """Run a short interval with the bound input.

        Returns:
            Saved history and world diagnostics.
        """
        return solver_instance.rollout(
            params, state, duration=3 * dt, save_dt=dt, errors="return"
        )

    with patch.object(wp, "launch", wraps=wp.launch) as calls:
        result, status = rollout()
    if device != "cpu":
        kernels = {c.args[0].key for c in calls.call_args_list if c.args}
        binding = solver_instance._scratch.binding
        prepared = (
            binding.layouts[0][1]._scratch.rollout
            if binding.layouts
            else binding.rollout
        )
        storage = prepared.sequences[0].scratch
        for stage in storage.stages:
            for model, group in stage.workspace.groups.items():
                aliases_result = stage.acceleration[model].ptr == group.result.ptr
                assert aliases_result == (len(storage.stages) == 1)
        if not isinstance(method, smx.RK4):
            assert "commit_euler_cuda_kernel" in kernels
            assert "scatter_accelerations_cuda_kernel" not in kernels
            assert "update_velocities_cuda_kernel" not in kernels
            assert "commit_trial_states_cuda_kernel" not in kernels
        else:
            assert storage.fused_step is not None
            assert len(storage.trials) == 3
            assert "combine_stage_rates_cuda_kernel" in kernels
            assert "_rk4_kernel" not in kernels
            assert "commit_euler_cuda_kernel" not in kernels
            assert "scatter_accelerations_cuda_kernel" in kernels
            assert "commit_trial_states_cuda_kernel" not in kernels
        assert "contract_strain_components_cuda_kernel" in kernels
        assert "gather_dynamics_inputs_cuda_kernel" in kernels
        assert "project_actuation_kernel" not in kernels
        if solver == "recursive":
            assert "compose_group_columns_cuda_kernel" in kernels
            assert "compose_trees_cuda_kernel" in kernels
        else:
            assert "solve_dense_groups_cuda_kernel" in kernels
    status.raise_if_failed()
    if device != "cpu":
        with wp.ScopedCapture(device=device) as capture:
            result, status = rollout()
    # Change the physical inputs after capture. Every replay must gather
    # the new fields once, even when the entry state buffers are reused.
    params[second][second.spec.root].length.fill_(0.19)
    for model in run.groups:
        state[model].v.fill_(0.007 if model is second else 0.003)
    if device != "cpu":
        wp.capture_launch(capture.graph)
    else:
        result, status = rollout()
    status.raise_if_failed()
    forces = {m: wp.zeros_like(state[m].v) for m in run.groups}
    forces[second].fill_(0.002)
    acceleration = run.forward_dynamics(params, state, external_force=forces)
    for model, ids in run.groups.items():
        reference = model.prepare(num_worlds=len(ids), **options)
        p = reference.parameters()
        if model is second:
            p[second.spec.root].length.fill_(0.19)
        x = reference.state(p)
        x.v.fill_(0.007 if model is second else 0.003)
        np.testing.assert_allclose(
            acceleration[model].numpy(),
            reference.forward_dynamics(p, x, external_force=forces[model]).numpy(),
            rtol=1e-9,
            atol=1e-11,
        )
        expected = reference.integrator(method, dt=dt).rollout(
            p, x, duration=3 * dt, save_dt=dt
        )
        for actual, target in (
            (result.state[model].q, expected.state.q),
            (result.state[model].v, expected.state.v),
        ):
            np.testing.assert_allclose(
                actual.numpy(), target.numpy(), rtol=1e-9, atol=1e-11
            )

    if device != "cpu":
        params[second][second.spec.root].length.fill_(-1.0)
        wp.capture_launch(capture.graph)
        np.testing.assert_array_equal(np.flatnonzero(status.code.numpy()), [4])
        assert status.operation.numpy()[4] == OPERATION_IDS["forward_dynamics"]
        np.testing.assert_array_equal(result.times[second].numpy(), 0.0)
        np.testing.assert_array_equal(
            result.state[second].v.numpy(),
            np.broadcast_to(
                state[second].v.numpy()[:, None, :], result.state[second].v.shape
            ),
        )
        params[second][second.spec.root].length.fill_(0.19)
        wp.capture_launch(capture.graph)
        status.raise_if_failed()

    state[second].v.fill_(float("nan"))
    if device != "cpu":
        wp.capture_launch(capture.graph)
    else:
        _, status = rollout()
    np.testing.assert_array_equal(np.flatnonzero(status.code.numpy()), [4])


@pytest.mark.parametrize("solver", ["dense", "recursive"])
@pytest.mark.parametrize("tree", [False, True])
def test_implicit_material_edits(device: str, solver: str, tree: bool) -> None:
    """Check that projected corrections follow edits in just one world.

    Args:
        device: CPU or CUDA device.
        solver: Method used to solve the implicit equations.
        tree: Include a branch with a moving parent.
    """
    model = mixed_rod_tree() if tree else bending_rod(rolling=False, order=2)
    run = model.prepare(
        backend="warp",
        device=device,
        num_worlds=2,
        dtype="float64",
        forward_dynamics_solver=solver,
    )
    link = model.spec.root
    params = (
        run.parameters().at[link].set(length=run.import_arrays(np.array([0.24, 0.24])))
    )
    state = run.state(params)
    state.q.fill_(0.01)
    state.v.fill_(0.02)
    method = smx.LinearlyImplicitEuler()
    stepper = run.integrator(method, dt=1e-4)
    initial = stepper.step(params, state).v.numpy().copy()
    dynamics = stepper._scratch.mechanics_workspace.groups[model].dynamics_workspace
    np.testing.assert_array_equal(stepper.step(params, state).v.numpy(), initial)
    if run.device.is_cuda:
        np.testing.assert_array_equal(
            dynamics.refresh_material_corrections.numpy(), [0, 0]
        )
    gravity = params[model].gravity
    original = gravity.numpy().copy()
    gravity.fill_(0.0)
    stepper.step(params, state)
    if run.device.is_cuda:
        np.testing.assert_array_equal(
            dynamics.refresh_material_corrections.numpy(), [0, 0]
        )
    gravity.assign(original)
    params[link].length.assign(np.array([0.26, 0.24]))
    edited = stepper.step(params, state).v.numpy().copy()
    assert not np.allclose(edited[0], initial[0])
    np.testing.assert_array_equal(edited[1], initial[1])
    if run.device.is_cuda:
        np.testing.assert_array_equal(
            dynamics.refresh_material_corrections.numpy(), [1, 0]
        )
    fresh = run.integrator(method, dt=1e-4)
    np.testing.assert_allclose(edited, fresh.step(params, state).v.numpy(), rtol=1e-12)
    longer = run.integrator(method, dt=2e-4)
    longer.step(params, state)
    if run.device.is_cuda:
        other = longer._scratch.mechanics_workspace.groups[model].dynamics_workspace
        np.testing.assert_allclose(
            other.material_inertia_corrections.numpy(),
            4 * dynamics.material_inertia_corrections.numpy(),
            rtol=1e-12,
        )


@pytest.mark.parametrize("layout", ["distinct", "controlled", "shared", "interleaved"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_rollout_capture_ownership(device: str, dtype: str, layout: str) -> None:
    """Alternate two captured rollouts and eager calls on one integrator.

    Args:
        device: Device for CUDA replay.
        dtype: Public precision for the trajectory and continuation.
        layout: Distinct passive or controlled layouts, matching rods or interleaved rotors.
    """
    if device == "cpu":
        pytest.skip("Graph ownership requires CUDA")
    rod = bending_rod(rolling=False, order=1)
    controlled = layout in ("controlled", "interleaved")
    if controlled:
        other = rotor()
        models = (
            [other, rod, rotor(), rod] if layout == "interleaved" else [rod, other, rod]
        )
    elif layout == "shared":
        models = [rod, bending_rod(rolling=False, order=1), rod]
    else:
        models = [rod, bending_rod(rolling=False, plane=None), rod]
    run = smx.ModelRuntime.from_models(
        models, backend="warp", device=device, dtype=dtype
    )
    solver = run.integrator(smx.LinearlyImplicitEuler(), dt=1e-5)
    params = [run.parameters() for _ in range(2)]
    inputs = [run.control() if controlled else None for _ in params]
    states = [run.state(p) for p in params]

    def evaluate(index: int) -> tuple:
        """Run the selected operand set.

        Args:
            index: Parameter and control pair to use.

        Returns:
            Saved trajectory and diagnostics.
        """
        return solver.rollout(
            params[index],
            states[index],
            inputs[index],
            duration=3e-5,
            save_at=[0.0, 1e-5],
            errors="return",
        )

    captures = []
    for i in range(2):
        states[i][rod].q.fill_(0.02 + 0.01 * i)
        params[i][rod.spec.root].length.fill_(0.15 + 0.04 * i)
        if controlled:
            inputs[i][other.spec.actuators[0]].u.fill_(1 + i)
        # Reuse the warmed transfers for the first capture and replace all
        # operands during the second capture.
        evaluate(0)[1].raise_if_failed()
        with wp.ScopedCapture(device=device) as capture:
            result, status = evaluate(i)
        captures.append((capture.graph, result, status))
    params[0][rod.spec.root].length.fill_(0.23)
    if controlled:
        inputs[0][other.spec.actuators[0]].u.fill_(4)
    for i in (1, 0, 1):
        expected, diagnostics = evaluate(i)
        diagnostics.raise_if_failed()
        evaluate(1 - i)[1].raise_if_failed()
        gc.collect()
        graph, result, status = captures[i]
        # Public diagnostics and checkpoint fields may be edited between
        # launches. None of them may become an input to the next replay.
        status.world_id.zero_()
        status.code.fill_(1)
        result.continuation.valid.zero_()
        result.continuation.state[rod].v.fill_(2.0)
        wp.capture_launch(graph)
        status.raise_if_failed()
        np.testing.assert_array_equal(
            status.world_id.numpy(), diagnostics.world_id.numpy()
        )
        np.testing.assert_array_equal(
            result.continuation.valid.numpy(), expected.continuation.valid.numpy()
        )
        for actual, reference in (
            (result.state, expected.state),
            (result.continuation.state, expected.continuation.state),
        ):
            for key, field in reference._leaves.items():
                if field.size:
                    np.testing.assert_array_equal(
                        actual._leaves[key].numpy(), field.numpy()
                    )


def test_euler_recording_modes(device: str) -> None:
    """Keep ordinary commands independent of tape preparation and solve fallback.

    Args:
        device: Device for packed Euler steps.
    """
    if device == "cpu":
        pytest.skip("Packed Euler steps require CUDA")
    rod = bending_rod(rolling=False)
    other = bending_rod(rolling=False, plane=None, order=2)
    run = smx.ModelRuntime.from_models([rod, other], backend="warp", device=device)
    params = run.parameters()
    state = run.state(params)
    state[rod].v.fill_(0.01)
    solver = run.integrator(smx.SemiImplicitEuler(), dt=1e-5)
    with wp.Tape():
        tape_binding = fixed._RolloutBinding(solver, params, state, None)
        assert tape_binding.capture_world_ids is None
        assert tape_binding.rollout.capture_endpoint is None
        recorded = solver.rollout(params, state, duration=2e-5)
    expected = solver.rollout(params, state, duration=2e-5)
    binding = solver._scratch.binding
    seq = binding.rollout.sequences[0]
    assert seq.scratch.fused_step is not None and not seq.scratch.trials
    assert len(seq.steps) == 2
    assert len(seq.tables.pack_physical_fields) == 1
    with wp.Tape():
        repeated = solver.rollout(params, state, duration=2e-5)
    assert solver._scratch.binding is binding
    for actual in (recorded, repeated):
        np.testing.assert_allclose(
            actual.state[rod].v.numpy(), expected.state[rod].v.numpy()
        )

    params[rod.spec.root].length.fill_(-1)
    fallback = run.integrator(smx.SemiImplicitEuler(), dt=1e-5)
    with patch.object(
        queries, "try_launch_batched_forward_dynamics", return_value=False
    ):
        result, status = fallback.rollout(params, state, duration=2e-5, errors="return")
    np.testing.assert_array_equal(np.flatnonzero(status.code.numpy()), [0])
    assert status.operation.numpy()[0] == OPERATION_IDS["forward_dynamics"]
    np.testing.assert_array_equal(result.times[rod].numpy(), 0)
    np.testing.assert_array_equal(
        result.continuation.state[rod].v.numpy(), state[rod].v.numpy()
    )


@pytest.mark.parametrize(
    "method",
    [
        smx.ExplicitRungeKutta(stages=(), weights=(1.0,)),
        smx.ExplicitRungeKutta(stages=((0.0,), (0.0, 0.5)), weights=(0.0, 0.0, 1.0)),
        smx.RK4(),
        smx.LinearlyImplicitEuler(),
    ],
)
def test_stage_acceptance(device: str, method: smx.IntegrationMethod) -> None:
    """Compare prepared updates with direct stepping across a partial CUDA warp.

    Args:
        device: Warp execution device.
        method: Fixed formula including intermediate stages with zero weights.
    """
    run = rotor().prepare(backend="warp", device=device, num_worlds=33, dtype="float64")
    params = run.parameters()
    state = run.state(params)
    state.v.fill_(0.125)
    control = run.control(motor=wp.array([[0.5]], device=device, dtype=wp.float64))
    solver = run.integrator(method, dt=0.001)
    expected = solver.step(params, state, control)
    actual = solver.rollout(params, state, control, duration=0.001).continuation.state
    for key, field in expected._leaves.items():
        np.testing.assert_allclose(
            actual._leaves[key].numpy(), field.numpy(), rtol=1e-13, atol=1e-14
        )


@pytest.mark.parametrize("num_dofs", [3, 12, 36])
@pytest.mark.parametrize("explicit", [False, True])
def test_endpoint_overflow(device: str, num_dofs: int, explicit: bool) -> None:
    """Roll back the entire world when a nonzero lane overflows float32.

    Args:
        device: Warp device alias.
        num_dofs: Coordinates per world, including a second pass over a row.
        explicit: Use the explicit tableau kernel or the partitioned update.
    """
    if device == "cpu":
        pytest.skip("Cooperative acceptance requires CUDA")
    count = 33
    fields = StateUpdate()
    fields.lanes_per_world = lanes_per_world(num_dofs)
    fields.world_ids = wp.array(np.arange(count)[::-1].copy(), dtype=int, device=device)
    widths = {"q": num_dofs, "v": num_dofs, "actuator_state": 3, "time": 1}
    for field, width in widths.items():
        initial = wp.ones((count, width), dtype=wp.float64, device=device)
        setattr(fields, field, initial)
        setattr(fields, "next_" + field, wp.zeros_like(initial))
    values = np.ones((count, num_dofs))
    values[-1, -1] = 1e39
    acceleration = wp.array(values, dtype=wp.float64, device=device)
    codes = wp.zeros(count, dtype=int, device=device)
    operations = wp.zeros_like(codes)
    threads = state_update_thread_count(fields)
    ends = wp.array([threads - 1], dtype=int, device=device)
    step = OPERATION_IDS["fixed_step"]
    dt = wp.float64(1.0)
    if explicit:
        rates = []
        for rate in (fields.v, acceleration, fields.actuator_state):
            entry = runge_kutta._WeightedRate()
            entry.values = rate
            entry.scale = dt
            rates.append(entry)
        kernel = runge_kutta.combine_stage_rates_cuda_kernel
        inputs = [
            wp.array([fields], dtype=StateUpdate, device=device),
            ends,
            wp.array(rates, dtype=runge_kutta._WeightedRate, device=device),
            1,
            False,
            dt,
            dt,
            True,
            True,
            codes,
            operations,
            step,
        ]
    else:
        update = partitioned._EulerUpdate()
        update.fields = fields
        update.acceleration = acceleration
        update.actuator_rate = fields.actuator_state
        kernel = partitioned.commit_euler_cuda_kernel
        inputs = [
            wp.array([update], dtype=partitioned._EulerUpdate, device=device),
            ends,
            dt,
            True,
            codes,
            operations,
            OPERATION_IDS["forward_dynamics"],
            step,
        ]
    wp.launch(kernel, dim=threads, inputs=inputs, device=device)
    np.testing.assert_array_equal(
        codes.numpy(), [StatusCode.INVALID_INPUT] + [0] * (count - 1)
    )
    np.testing.assert_array_equal(operations.numpy(), [step] + [0] * (count - 1))
    for field in widths:
        actual = getattr(fields, "next_" + field).numpy()
        np.testing.assert_array_equal(actual[-1], 1.0)
        np.testing.assert_array_equal(
            actual[:-1], 3.0 if field == "q" and not explicit else 2.0
        )
