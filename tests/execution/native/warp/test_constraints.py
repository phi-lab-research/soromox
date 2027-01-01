"""Constraint equations in Warp."""

from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest
import warp as wp

import soromox as smx
import soromox.model as sm
from soromox.execution.arrays import State
from soromox.execution.constraints import EquationBlock
from soromox.execution.warp.constraints.dynamics import _solve_dynamics
from soromox.execution.warp.constraints.independent_blocks import (
    identify_independent_blocks,
)
from soromox.execution.warp.mechanics import kernels, queries
from soromox.execution.warp.mechanics.frame_response import frame_response
from soromox.execution.warp.mechanics.workspace import allocate_workspace
from soromox.execution.warp.scheduling import commands
from soromox.execution.warp.scheduling.cpu import partitions
from tests.cases.mechanisms import (
    compliant_arm,
    mixed_rod_tree,
    rotary_stage,
    uniform_rod,
)
from tests.execution.constraint_cases import (
    check_activation_order_products,
    check_constrained_steps,
    check_constraints,
    check_floating_pin,
    check_four_bar,
    check_projected_impedance,
    check_projection_budget,
    check_projection_momentum,
    check_repeated_activations,
    check_transmission_bias,
    floating_pin,
)
from tests.execution.integration_cases import rotor


@pytest.mark.parametrize("solver", ["dense", "recursive"])
def test_constraints(device: str, solver: str) -> None:
    """Check both retained mechanical responses.

    Args:
        device: CPU or CUDA device.
        solver: Inertia algorithm.
    """
    for check in (
        check_constraints,
        check_floating_pin,
        check_projection_budget,
        check_projection_momentum,
    ):
        check(
            lambda m: m.prepare(
                backend="warp",
                device=device,
                num_worlds=2,
                dtype="float64",
                forward_dynamics_solver=solver,
            ),
            lambda value: value.numpy(),
        )


@pytest.mark.parametrize("solver", ["dense", "recursive"])
def test_bilateral_products(device: str, solver: str) -> None:
    """Check shared force gradients with a locked downstream hinge.

    Args:
        device: Warp device.
        solver: Mechanical factorization.
    """
    tree = compliant_arm()
    lock = sm.CoordinateConstraint(
        "lock", tree.joints[1].coordinate(), 0.0, relation="equal"
    )
    runtime = (
        tree.with_constraints(lock)
        .build()
        .prepare(
            backend="warp",
            device=device,
            num_worlds=2,
            dtype="float64",
            forward_dynamics_solver=solver,
        )
    )
    params = runtime.parameters()
    state = runtime.state(params)
    load = runtime.import_arrays(np.array([[0.2, -0.8]]))
    seed = runtime.import_arrays(np.array([[0.4, 0.1], [0.7, 0.2]]))
    inertia = runtime.inertia_matrix(params, state).numpy()
    for policy in ("analytic", "autodiff", "mixed"):
        query = runtime.query(
            "forward_dynamics", wrt=("external_force",), derivative_mode=policy
        )
        with query.linearize(params, state, external_force=load)[1] as linear:
            tangent = linear.jvp(external_force=load).numpy()
            adjoint = linear.vjp(seed).external_force.numpy()
        np.testing.assert_allclose(tangent[:, 0], 0.2 / inertia[:, 0, 0])
        np.testing.assert_allclose(tangent[:, 1], 0.0, atol=1e-12)
        np.testing.assert_allclose(adjoint, [[1.1 / inertia[0, 0, 0], 0]], atol=1e-12)


def test_shared_constraint_frames(device: str) -> None:
    """Evaluate shared endpoints once per configuration.

    Args:
        device: Warp device alias.
    """
    tree = compliant_arm()
    anchor = sm.world_frame.offset(sm.Transform(xyz=(0.9, 0.0, 0.0)))
    for index in range(4):
        tree = tree.constrain(f"pin{index}", anchor, tree.links[1].tip, kind="point")
    runtime = tree.build().prepare(backend="warp", device=device, dtype="float64")
    params = runtime.parameters()
    state = runtime.state(params)
    with patch(
        "soromox.execution.warp.constraints.equations.frame_response",
        wraps=frame_response,
    ) as evaluate:
        rows = runtime.constraint_equations(params, state).values
        assert evaluate.call_count == 2
        updated = runtime.state(params, q=runtime.import_arrays(np.array([[0.2, 0.0]])))
        moved = runtime.constraint_equations(params, updated).values
        assert evaluate.call_count == 4
    assert not np.array_equal(rows.position_error.numpy(), moved.position_error.numpy())
    for start in (3, 6, 9):
        np.testing.assert_array_equal(
            moved.jacobian.numpy()[:, start : start + 3], moved.jacobian.numpy()[:, :3]
        )


@pytest.mark.parametrize("solver", ["dense", "recursive"])
def test_closure_motion_from_dynamics(device: str, solver: str) -> None:
    """Compare all shared closure rows to independent paths on a moving fork.

    Args:
        device: Warp device alias.
        solver: Storage format of the composed columns.
    """
    tree = mixed_rod_tree()
    trunk, spacer, branch = tree.spec.links
    plate = tree.spec.inertias[0].frame
    offset = branch.frame(s=0.07, offset_yz=(0.002, -0.001))
    spec = tree.spec.constrain("bridge", spacer.tip, offset, kind="weld")
    spec = spec.constrain("plate", plate, offset, kind="point")
    model = spec.build(
        spatial_discretization={
            item.link: item.spatial_discretization for item in tree.link_layouts
        }
    )
    runtime = model.prepare(
        backend="warp",
        device=device,
        num_worlds=5,
        dtype="float64",
        forward_dynamics_solver=solver,
    )
    params = runtime.parameters()
    rng = np.random.default_rng(182)
    shape = (5, model.num_generalized_velocities)
    state = runtime.state(params, q=runtime.import_arrays(rng.normal(size=shape)))
    for length in (0.24, 0.23):
        params[trunk].length.fill_(length)
        state.v.assign(rng.normal(size=shape))
        reference = runtime.constraint_equations(params, state).values
        # Every moving frame must use the free solve, including the shared
        # offset and the frame already present as an attached inertia.
        with patch(
            "soromox.execution.warp.mechanics.frame_response.launch_pack_operands",
            side_effect=AssertionError("unexpected separate motion evaluation"),
        ):
            # Nine equations for three velocities require compliance.
            _, status, rows, _ = _solve_dynamics(params, state, spec.closures, 1.0)
        status.raise_if_failed()
        for actual, expected in zip(rows, reference, strict=True):
            np.testing.assert_allclose(
                actual.numpy(), expected.numpy(), rtol=1e-10, atol=1e-11
            )


@pytest.mark.parametrize("solver", ["dense", "recursive"])
def test_shared_motion_failure_recovery(device: str, solver: str) -> None:
    """Keep invalid base orientations local to one world and one evaluation.

    Args:
        device: Warp device alias.
        solver: Forward dynamics algorithm.
    """
    model = floating_pin()
    runtime = model.prepare(
        backend="warp",
        device=device,
        num_worlds=2,
        forward_dynamics_solver=solver,
    )
    params = runtime.parameters()
    state = runtime.state(params)
    expected = runtime.forward_dynamics(params, state).numpy().copy()
    initial = state.q.numpy().copy()
    invalid = initial.copy()
    invalid[1, :4] = 0
    state.q.assign(invalid)
    acceleration, status = runtime.forward_dynamics(params, state, errors="return")
    np.testing.assert_array_equal(status.code.numpy(), [0, 1])
    np.testing.assert_allclose(acceleration.numpy()[0], expected[0])
    state.q.assign(initial)
    np.testing.assert_allclose(
        runtime.forward_dynamics(params, state).numpy(), expected
    )


def test_compact_frame_inputs(device: str) -> None:
    """Validate active inputs independently of prior frame scratch on replay.

    Args:
        device: Warp device alias.
    """
    if not wp.get_device(device).is_cuda:
        pytest.skip("CUDA frame stages require CUDA")
    tree = mixed_rod_tree()
    _, spacer, branch = tree.spec.links
    spec = tree.spec.constrain("bridge", spacer.tip, branch.tip, kind="point")
    model = spec.build(
        spatial_discretization={
            item.link: item.spatial_discretization for item in tree.link_layouts
        }
    )
    runtime = model.prepare(
        backend="warp", device=device, num_worlds=2, dtype="float64"
    )
    params = runtime.parameters()
    state = runtime.state(params)
    runtime.constraint_equations(params, state)
    groups = [
        group
        for group in runtime._workspaces.frame_responses.values()
        if group.cuda_frame_valid is not None
        and group.motion_workspace.strain_basis.components.shape[0]
        < model.num_generalized_velocities
    ]
    assert groups
    with wp.ScopedCapture(device=device) as capture:
        rows = runtime.constraint_equations(params, state).values
    initial = state.q.numpy().copy()
    for invalid in (False, True, False):
        for group in groups:
            group.packed_params.fill_(float("nan"))
        q = initial.copy()
        if invalid:
            q[0] = np.nan
        state.q.assign(q)
        wp.capture_launch(capture.graph)
        error = rows.position_error.numpy()
        np.testing.assert_allclose(error[1], [0.07, 0, 0], atol=1e-12)
        if invalid:
            assert np.isnan(error[0]).all()
        else:
            np.testing.assert_array_equal(error[0], error[1])


def test_cpu_constraint_batch() -> None:
    """Join CPU workers once for all frame evaluations and equation assembly."""
    tree = compliant_arm()
    for index, link in enumerate(tree.links):
        tree = tree.constrain(f"pin{index}", sm.world_frame, link.tip, kind="point")
    runtime = tree.build().prepare(
        backend="warp", device="cpu", dtype="float64", num_worlds=8, num_threads=3
    )
    params = runtime.parameters()
    state = runtime.state(params)
    with patch.object(
        partitions, "run_world_ranges", wraps=partitions.run_world_ranges
    ) as submit:
        rows = runtime.constraint_equations(params, state).values
        assert submit.call_count == 1
    jac = rows.jacobian.numpy()
    np.testing.assert_array_equal(jac, np.broadcast_to(jac[0], jac.shape))
    assert np.any(jac[0, :3] != jac[0, 3:])


def test_weld_acceleration(device: str) -> None:
    """Check a moving weld against a directional difference of its twist.

    Args:
        device: Warp device.
    """
    tree = compliant_arm()
    spec = tree.constrain("weld", sm.world_frame, tree.links[1].tip, kind="weld")
    runtime = spec.build().prepare(
        backend="warp", device=device, num_worlds=2, dtype="float64"
    )
    params = runtime.parameters()
    q = np.array([[0.0, 0.0], [0.4, -0.3]])
    v = np.array([[0.3, -0.2], [-0.6, 0.4]])

    def equations(dt: float) -> EquationBlock:
        """Displace both joints along a fixed velocity."""
        state = runtime.state(
            params, q=runtime.import_arrays(q + dt * v), v=runtime.import_arrays(v)
        )
        return runtime.constraint_equations(params, state).values

    expected = (
        equations(1e-5).velocity_error.numpy() - equations(-1e-5).velocity_error.numpy()
    ) / 2e-5
    np.testing.assert_allclose(
        equations(0.0).acceleration_bias.numpy(), expected, atol=2e-10
    )
    state = runtime.state(params)
    load = runtime.import_arrays(v)
    query = runtime.query(
        "forward_dynamics", wrt=("external_force",), derivative_mode="autodiff"
    )
    with query.linearize(params, state, external_force=load)[1] as linear:
        np.testing.assert_allclose(
            linear.jvp(external_force=load).numpy(), 0.0, atol=1e-10
        )


def test_constrained_steps(device: str) -> None:
    """Check Warp stage projection, actuator state and captured responses.

    Args:
        device: CPU or CUDA device.
    """
    check_constrained_steps(
        lambda m: m.prepare(
            backend="warp",
            device=device,
            num_worlds=2,
            dtype="float64",
            forward_dynamics_solver="recursive",
        ),
        lambda x: wp.array(x, dtype=wp.float64, device=device),
        lambda x: x.numpy(),
    )


def test_mixed_constraints(device: str) -> None:
    """Keep open and closed models in local order throughout a rollout.

    Args:
        device: CPU or CUDA device.
    """
    tree = compliant_arm()
    lock = sm.CoordinateConstraint(
        "lock", tree.joints[1].coordinate(), 0.0, relation="equal"
    )
    locked = tree.with_constraints(lock).build()
    free = rotor()
    runtime = smx.ModelRuntime.from_models(
        [locked, free, locked], backend="warp", device=device, dtype="float64"
    )
    params = runtime.parameters()
    state = runtime.state(params)
    rows = runtime.constraint_equations(params, state)
    assert rows[locked][lock].jacobian.shape == (2, 1, 2)
    assert rows[free].values.jacobian.shape == (1, 0, 1)
    projected = runtime.project_state(params, state)
    force = {
        locked: wp.ones((2, 2), dtype=wp.float64, device=device),
        free: wp.ones((1, 1), dtype=wp.float64, device=device),
    }
    result = runtime.forward_dynamics(params, projected, external_force=force)
    np.testing.assert_allclose(result[locked].numpy()[:, 1], 0.0, atol=1.0e-11)
    np.testing.assert_allclose(result[free].numpy(), 1.0)
    solver = runtime.integrator(smx.LinearlyImplicitEuler(), dt=0.001)
    saved = solver.rollout(params, state, duration=0.002, save_dt=0.001)
    np.testing.assert_allclose(
        saved.continuation.state[locked].v.numpy(), 0.0, atol=1.0e-11
    )


def test_four_bar(device: str) -> None:
    """Check an independent loop reference.

    Args:
        device: CPU or CUDA device.
    """
    check_four_bar(
        lambda m: m.prepare(
            backend="warp",
            device=device,
            num_worlds=2,
            dtype="float64",
            forward_dynamics_solver="recursive",
        ),
        lambda x: wp.array(x, dtype=wp.float64, device=device),
        lambda x: x.numpy(),
    )


@pytest.mark.parametrize(
    "method", [smx.SemiImplicitEuler(), smx.LinearlyImplicitEuler(), smx.RK4()]
)
def test_projected_step_products(device: str, method: smx.IntegrationMethod) -> None:
    """Check both derivative directions through a locked motor and filter.

    Args:
        device: Warp device.
        method: Fixed step method.
    """
    tree = rotor().spec
    lock = sm.TransmissionCoordinateConstraint(
        "lock", tree.actuators[0], 0.0, relation="equal"
    )
    runtime = (
        tree.with_constraints(lock)
        .build()
        .prepare(
            backend="warp",
            device=device,
            num_worlds=2,
            dtype="float64",
            forward_dynamics_solver="recursive",
        )
    )
    p = runtime.parameters()
    x = runtime.state(p)
    u = runtime.control(motor=runtime.import_arrays(np.ones((1, 1))))
    step = runtime.integrator(method, dt=0.001).query("step", wrt=("control",))
    y, linear = step.linearize(p, x, u)
    with linear:
        tangent = linear.jvp(control=u)
        np.testing.assert_allclose(tangent.q.numpy(), 0.0, atol=1.0e-12)
        np.testing.assert_allclose(tangent.v.numpy(), 0.0, atol=1.0e-12)
        np.testing.assert_allclose(
            tangent.actuator_state.numpy(), y.actuator_state.numpy(), rtol=1.0e-10
        )
        gradient = linear.vjp(
            y.tangent(actuator_state=runtime.import_arrays(np.ones((2, 1))))
        )
        np.testing.assert_allclose(
            gradient.control.motor.numpy(), y.actuator_state.numpy().sum(), rtol=1.0e-10
        )


def test_normal_force_products(device: str) -> None:
    """Distinguish binding, separating and ambiguous stops in a load derivative.

    Args:
        device: CPU or CUDA device.
    """
    tree = rotor().spec
    bound = sm.CoordinateConstraint(
        "stop", tree.root_joint.coordinate(), 0.0, relation="upper"
    )
    runtime = (
        tree.with_constraints(bound)
        .build()
        .prepare(backend="warp", device=device, dtype="float64", num_worlds=2)
    )
    p = runtime.parameters()
    x = runtime.state(p)
    op = runtime.query("forward_dynamics", wrt=("external_force",))
    load = runtime.import_arrays(np.array([[1.0], [-1.0]]))
    with op.linearize(p, x, external_force=load)[1] as linear:
        np.testing.assert_allclose(
            linear.jvp(external_force=load).numpy(), [[0.0], [-1.0]]
        )
        np.testing.assert_allclose(
            linear.vjp(load).external_force.numpy(), [[0.0], [-1.0]]
        )
    with pytest.raises(smx.NumericalError):
        op.linearize(p, x, external_force=wp.zeros_like(load))
    step = runtime.integrator(smx.SemiImplicitEuler(), dt=0.001).query(
        "step", wrt=("state",)
    )
    with pytest.raises(smx.NumericalError):
        step.linearize(p, x)


@pytest.mark.parametrize("distance", [0.0, 128.0])
def test_pinned_rod_rollout(device: str, distance: float) -> None:
    """Replay a spatial closure on a floating, deformable mechanism.

    Args:
        device: CPU or CUDA device.
        distance: Translation of both the mount and its sliding base.
    """
    beam = uniform_rod("beam", 0.2)
    mount = sm.Transform(
        xyz=(distance, 0.0, 0.0), rpy=(0.0, 0.0, np.pi / 2 if distance else 0.0)
    )
    target = np.asarray(mount.xyz) + np.asarray(mount.rotation) @ (
        distance + 0.2,
        0.0,
        0.0,
    )
    anchor = sm.world_frame.offset(sm.Transform(xyz=target))
    tree = sm.ModelSpec(
        beam, root_joint=sm.JointSpec.free(parent_xform=mount)
    ).constrain("tip", anchor, beam.tip, kind="point")
    model = tree.build(
        spatial_discretization=sm.GVS.legendre(
            order=1, strain_components=("kappa_y", "kappa_z")
        )
    )
    runtime = model.prepare(
        backend="warp",
        device=device,
        dtype="float64",
        num_worlds=2,
        forward_dynamics_solver="recursive",
    )
    params = runtime.parameters()
    initial = runtime.state(params)
    q = initial.q.numpy().copy()
    q[:, 4] = distance
    initial.q.assign(q)
    step = runtime.integrator(
        smx.LinearlyImplicitEuler(),
        dt=1.0e-4,
        projection_max_iterations=4,
        projection_tolerance=1.0e-12,
    )
    expected = step.step(params, step.step(params, initial))
    actual = step.rollout(params, initial, duration=2.0e-4).continuation.state
    np.testing.assert_allclose(actual.v.numpy(), expected.v.numpy(), atol=1.0e-11)
    assert np.linalg.norm(actual.v.numpy()) > 0.0
    equations = runtime.constraint_equations(params, actual).values
    np.testing.assert_allclose(equations.position_error.numpy(), 0.0, atol=1.0e-11)
    np.testing.assert_allclose(equations.velocity_error.numpy(), 0.0, atol=1.0e-11)
    if runtime.device.is_cuda:
        status = runtime.status()
        graph = step.capture(params, initial, runtime.control(), steps=2, status=status)
        graph.launch()
        status.raise_if_failed()
        np.testing.assert_allclose(initial.v.numpy(), expected.v.numpy(), atol=1.0e-11)


@pytest.mark.parametrize("solver", ["recursive", "dense"])
@pytest.mark.parametrize("mode", ["mixed", "autodiff"])
def test_activation_products(device: str, solver: str, mode: str) -> None:
    """Differentiate the activation time of a coupled constraint in one of two worlds.

    Args:
        device: Warp device.
        solver: Mechanical response method.
        mode: Local derivative rule.
    """
    tree = rotary_stage()
    stop = sm.CoordinateConstraint(
        "limit", tree.joints[1].coordinate(), 0.0, relation="upper"
    )
    runtime = (
        tree.with_constraints(stop)
        .build()
        .prepare(
            backend="warp",
            device=device,
            dtype="float64",
            num_worlds=2,
            forward_dynamics_solver=solver,
        )
    )
    params = runtime.parameters()
    initial = np.array([[0.0, -0.0004], [0.0, -0.002]])
    speed = runtime.import_arrays(np.array([[0.0, 1.0], [0.0, 1.0]]))
    state = runtime.state(params, q=runtime.import_arrays(initial), v=speed)
    integrator = runtime.integrator(smx.SemiImplicitEuler(), dt=0.001)
    step = integrator.query("step", wrt=("state",), derivative_mode=mode)
    output, linear = step.linearize(params, state)
    with linear:
        direction = state.tangent(q=speed)
        gradient = linear.jvp(state=direction)
        cotangent = linear.vjp(output.tangent(q=runtime.import_arrays(np.ones((2, 2)))))
        np.testing.assert_allclose(
            gradient.q.numpy(), [[1 / 16, 0.0], [0.0, 1.0]], atol=1e-10
        )
        np.testing.assert_allclose(
            cotangent.state.q.numpy()[:, 1], [1 / 16, 1.0], atol=1e-10
        )


def test_transmission_bias(device: str) -> None:
    """Compare signed routed accelerations with differences of physical rates.

    Args:
        device: CPU or CUDA device.
    """
    check_transmission_bias("warp", device, lambda array: array.numpy())


def test_replay_bound_crossing(device: str) -> None:
    """Replay separated, approaching and initially violated bounds in one graph.

    Args:
        device: Warp device alias.
    """
    if device == "cpu":
        pytest.skip("Graph capture requires CUDA")
    tree = rotary_stage()
    stop = sm.CoordinateConstraint(
        "stop", tree.joints[1].coordinate(), 0.0, relation="upper"
    )
    runtime = (
        tree.with_constraints(stop)
        .build()
        .prepare(backend="warp", device=device, dtype="float64")
    )
    params = runtime.parameters()
    initial = runtime.state(params, q=runtime.import_arrays(np.array([[0.0, -1.0]])))
    solver = runtime.integrator(smx.LinearlyImplicitEuler(), dt=0.001)
    status = runtime.status()
    graph = solver.capture(params, initial, runtime.control(), steps=4, status=status)
    for position, expected in (
        (-1.0, [0.0, -0.996]),
        (-0.0025, [0.0015 / 16, 0.0]),
        (0.1, [0.004 / 16, 0.0]),
        (-1.0, [0.0, -0.996]),
    ):
        initial.q.assign(np.array([[0.0, position]]))
        initial.v.assign(np.array([[0.0, 1.0]]))
        graph.launch()
        status.raise_if_failed()
        np.testing.assert_allclose(initial.q.numpy()[0], expected, atol=1e-11)


def test_simultaneous_activations(device: str) -> None:
    """Check device replay and ambiguous activation order for two stops.

    Args:
        device: CPU or CUDA device.
    """
    spec = rotary_stage()
    stops = tuple(
        sm.CoordinateConstraint(j.name, j.coordinate(), 0.0, relation="upper")
        for j in spec.joints
    )
    runtime = (
        spec.with_constraints(*stops)
        .build()
        .prepare(
            backend="warp",
            device=device,
            dtype="float64",
            max_concurrent_loads=1,
            forward_dynamics_solver="recursive",
        )
    )
    p = runtime.parameters()
    x = runtime.state(
        p,
        q=runtime.import_arrays(np.array([[-0.0004, -0.0004]])),
        v=runtime.import_arrays(np.ones((1, 2))),
    )
    solver = runtime.integrator(smx.SemiImplicitEuler(), dt=0.001)
    with pytest.raises(smx.NumericalError):
        solver.query("step", wrt=("state",)).linearize(p, x)
    if device != "cpu":
        status = runtime.status()
        graph = solver.capture(p, x, runtime.control(), steps=1, status=status)
        graph.launch()
        status.raise_if_failed()
        np.testing.assert_allclose(x.q.numpy(), 0.0, atol=1e-10)
        np.testing.assert_allclose(x.v.numpy(), 0.0, atol=1e-10)
        # The second joint hits first. Its impulse alone sends the first
        # joint into its stop, with no change to the recorded launch graph.
        x.q.assign(np.array([[-0.00002, -0.0004]]))
        x.v.assign(np.array([[0.0, 1.0]]))
        graph.launch()
        status.raise_if_failed()
        np.testing.assert_allclose(x.q.numpy(), 0.0, atol=1e-10)
        np.testing.assert_allclose(x.v.numpy(), 0.0, atol=1e-10)


def test_release_derivative(device: str) -> None:
    """Check the derivative of release time against two nearby trajectories.

    Args:
        device: CPU or CUDA device.
    """
    spec = rotor().spec
    stop = sm.CoordinateConstraint(
        "stop", spec.root_joint.coordinate(), 0.0, relation="upper"
    )
    runtime = (
        spec.with_constraints(stop)
        .build()
        .prepare(backend="warp", device=device, dtype="float64")
    )
    p = runtime.parameters()
    speed = runtime.import_arrays(np.ones((1, 1)))
    load = runtime.import_arrays(np.array([[-2.0]]))
    control = runtime.control(motor=load)

    def state(offset: float) -> State:
        """Perturb the initial distance to the stop."""
        return runtime.state(
            p,
            q=runtime.import_arrays(np.array([[-0.0004 + offset]])),
            v=speed,
            actuator_state=load,
        )

    solver = runtime.integrator(smx.RK4(), dt=0.001)
    initial = state(0.0)
    query = solver.query("step", wrt=("state",))
    with query.linearize(p, initial, control)[1] as linear:
        slope = linear.jvp(state=initial.tangent(q=speed))
        plus, minus = (solver.step(p, state(h), control) for h in (1e-7, -1e-7))
        for field in ("q", "v"):
            reference = (
                getattr(plus, field).numpy() - getattr(minus, field).numpy()
            ) / 2e-7
            np.testing.assert_allclose(
                getattr(slope, field).numpy(), reference, rtol=1e-6, atol=1e-9
            )


def test_activation_order_products(device: str) -> None:
    """Check derivatives for both orders in which two constraints can activate.

    Args:
        device: CPU or CUDA device.
    """
    check_activation_order_products(
        lambda m: m.prepare(
            backend="warp",
            device=device,
            num_worlds=2,
            dtype="float64",
            forward_dynamics_solver="recursive",
        ),
        lambda x: wp.array(x, dtype=wp.float64, device=device),
        lambda x: x.numpy(),
    )


def test_repeated_activations(device: str) -> None:
    """Check repeated constraint activations and their derivatives.

    Args:
        device: CPU or CUDA device.
    """
    check_repeated_activations(
        lambda m: m.prepare(
            backend="warp",
            device=device,
            num_worlds=2,
            dtype="float64",
            forward_dynamics_solver="recursive",
        ),
        lambda x: wp.array(x, dtype=wp.float64, device=device),
        lambda x: x.numpy(),
    )


def test_recursive_implicit_constraint_derivative(device: str) -> None:
    """Compare the constrained step tangent with a centered difference.

    Args:
        device: Warp device alias.
    """
    tree = compliant_arm()
    lock = sm.CoordinateConstraint(
        "lock", tree.joints[1].coordinate(), 0.0, relation="equal"
    )
    runtime = (
        tree.with_constraints(lock)
        .build()
        .prepare(
            backend="warp",
            device=device,
            dtype="float64",
            forward_dynamics_solver="recursive",
        )
    )
    params = runtime.parameters()
    solver = runtime.integrator(smx.LinearlyImplicitEuler(), dt=0.05)
    direction = runtime.import_arrays(np.array([[1.0, 0.0]]))
    state = runtime.state(params, q=runtime.import_arrays(np.array([[0.3, 0.0]])))
    with solver.query("step", wrt=("state",)).linearize(params, state)[1] as linear:
        tangent = linear.jvp(state=state.tangent(q=direction)).v.numpy()
    h = 1.0e-5
    plus, minus = [
        solver.step(
            params,
            runtime.state(
                params, q=runtime.import_arrays(np.array([[0.3 + offset, 0.0]]))
            ),
        ).v.numpy()
        for offset in (h, -h)
    ]
    np.testing.assert_allclose(tangent, (plus - minus) / (2 * h), atol=1.0e-8)


def test_projection_replay(device: str) -> None:
    """Reuse one graph or CPU pool with different convergence masks.

    Args:
        device: Warp device alias.
    """
    tree = compliant_arm()
    anchor = sm.world_frame.offset(sm.Transform(xyz=(0.9, 0.0, 0.0)))
    model = tree.constrain("pin", anchor, tree.links[1].tip, kind="point").build()
    options = {"num_threads": 3} if device == "cpu" else {}
    runtime = model.prepare(
        backend="warp", device=device, num_worlds=7, dtype="float64", **options
    )
    params = runtime.parameters()
    guess = runtime.state(params)
    runtime.project_state(params, guess)
    if device != "cpu":
        with wp.ScopedCapture(device=device) as capture:
            projected, status = runtime.project_state(params, guess, errors="return")
    for count in (0, 5, 7, 0):
        data = np.zeros((7, 2))
        data[:count, 0] = 0.25
        guess.q.assign(data)
        if device == "cpu":
            projected, status = runtime.project_state(params, guess, errors="return")
        else:
            wp.capture_launch(capture.graph)
        status.raise_if_failed()
        np.testing.assert_allclose(projected.q.numpy(), 0.0, atol=2.0e-11)


def test_integrator_projection_budget(device: str) -> None:
    """Apply the projection budget at step entry and report failed worlds.

    Args:
        device: Warp device alias.
    """
    tree = compliant_arm()
    anchor = sm.world_frame.offset(sm.Transform(xyz=(0.9, 0.0, 0.0)))
    model = tree.constrain("pin", anchor, tree.links[1].tip, kind="point").build()
    runtime = model.prepare(
        backend="warp", device=device, dtype="float64", num_worlds=2
    )
    params = runtime.parameters()
    guess = runtime.state(
        params, q=runtime.import_arrays(np.array([[0.0, 0.0], [0.2, 0.0]]))
    )
    with pytest.raises(ValueError, match="max_iterations"):
        runtime.integrator(smx.RK4(), dt=0.001, projection_max_iterations=0)
    with pytest.raises(ValueError, match="tolerance"):
        runtime.integrator(smx.RK4(), dt=0.001, projection_tolerance=float("nan"))
    limited = runtime.integrator(smx.RK4(), dt=0.001, projection_max_iterations=1)
    _, status = limited.step(params, guess, errors="return")
    np.testing.assert_array_equal(status.code.numpy(), [0, 3])
    solver = runtime.integrator(
        smx.RK4(), dt=0.001, projection_max_iterations=5, projection_tolerance=1.0e-10
    )
    result = solver.step(params, guess)
    np.testing.assert_allclose(result.q.numpy(), 0.0, atol=2.0e-10)


def _pinned_branches(*, floating: bool = False, bridge: bool = False) -> sm.Model:
    """Create a fork with pins declared in reverse traversal order.

    Args:
        floating: Share the velocity of a moving support.
        bridge: Connect both tips with one of the closures.

    Returns:
        A pair of pinned deformable rods.
    """
    base = sm.LinkSpec(
        "mount",
        mass=1.0,
        com=(0.0, 0.0, 0.0),
        inertia_com=sm.diagonal_inertia(0.01, 0.01, 0.01),
        tip=(0.1, 0.0, 0.0),
    )
    first, second = uniform_rod("first", 0.2), uniform_rod("second", 0.2)
    mount = sm.JointSpec.free() if floating else sm.JointSpec.fixed()
    spec = (
        sm.ModelSpec(base, root_joint=mount)
        .attach(first, parent=base.base)
        .attach(second, parent=base.base)
    )
    anchor = sm.world_frame.offset(sm.Transform(xyz=(0.2, 0.0, 0.0)))
    spec = spec.constrain("second_pin", anchor, second.tip, kind="point")
    spec = spec.constrain(
        "first_pin", second.tip if bridge else anchor, first.tip, kind="point"
    )
    return spec.build(
        spatial_discretization=sm.GVS.legendre(
            order=0, strain_components=("kappa_y", "kappa_z", "sigma_x")
        )
    )


@pytest.mark.parametrize("solver", ["dense", "recursive"])
def test_rollout_projection_motion(device: str, solver: str) -> None:
    """Use just one traversal per iterate on a moving, fully constrained fork.

    Args:
        device: CPU or CUDA test device.
        solver: Inertia factorization to exercise.
    """
    model = _pinned_branches(floating=True, bridge=True)
    runtime = model.prepare(
        backend="warp",
        device=device,
        num_worlds=5,
        dtype="float64",
        forward_dynamics_solver=solver,
        **({"num_threads": 3} if device == "cpu" else {}),
    )
    params = runtime.parameters()
    initial = runtime.state(params)
    rng = np.random.default_rng(19)
    q = initial.q.numpy().copy()
    q[1:, -6:] = rng.normal(0.0, 0.04, (4, 6))
    initial.q.assign(q)
    initial.v.assign(rng.normal(0.0, 0.1, initial.v.shape))
    method = runtime.integrator(smx.LinearlyImplicitEuler(), dt=1e-4)
    reference = method.step(params, initial)
    reference = method.step(params, reference)
    with (
        patch(
            "soromox.execution.warp.constraints.projection.launch_projection_motion",
            wraps=queries.launch_projection_motion,
        ) as traversal,
        patch(
            "soromox.execution.warp.constraints.equations.frame_response",
            side_effect=AssertionError("unexpected independent frame evaluation"),
        ),
        patch(
            "soromox.execution.warp.constraints.projection.factor_inertia",
            wraps=queries.factor_inertia,
        ) as factor,
    ):
        actual = method.rollout(params, initial, duration=2e-4).continuation.state
    assert traversal.called and factor.called
    assert all(call.kwargs["motion_ready"] for call in factor.call_args_list)
    np.testing.assert_allclose(actual.q.numpy(), reference.q.numpy(), atol=1e-10)
    np.testing.assert_allclose(actual.v.numpy(), reference.v.numpy(), atol=1e-9)
    rows = runtime.constraint_equations(params, actual).values
    np.testing.assert_allclose(rows.position_error.numpy(), 0, atol=1e-10)
    np.testing.assert_allclose(rows.velocity_error.numpy(), 0, atol=1e-10)


def test_partial_cpu_projection() -> None:
    """Keep independent CPU frame paths when one branch is unconstrained."""
    tree = _pinned_branches(floating=True)
    spec = replace(tree.spec, closures=tree.spec.closures[:1])
    model = spec.build(
        spatial_discretization={
            item.link: item.spatial_discretization
            for item in tree.link_layouts
            if item.spatial_discretization is not None
        }
    )
    runtime = model.prepare(
        backend="warp", device="cpu", dtype="float64", num_worlds=3, num_threads=2
    )
    params = runtime.parameters()
    state = runtime.state(params)
    method = runtime.integrator(smx.LinearlyImplicitEuler(), dt=1e-4)
    reference = method.step(params, state)
    with patch(
        "soromox.execution.warp.constraints.projection.launch_projection_motion",
        side_effect=AssertionError(
            "unrelated branch visited during position correction"
        ),
    ):
        actual = method.rollout(params, state, duration=1e-4).continuation.state
    np.testing.assert_allclose(actual.v.numpy(), reference.v.numpy(), atol=1e-10)


def test_projection_partition() -> None:
    """Prove independence structurally and reject a shared base or tip bridge."""
    model = _pinned_branches()
    assert identify_independent_blocks(model, model.spec.closures) == (
        (3, 4, 5),
        (0, 1, 2),
    )
    for model in (_pinned_branches(floating=True), _pinned_branches(bridge=True)):
        assert not identify_independent_blocks(model, model.spec.closures)


@pytest.mark.parametrize("solver", ["dense", "recursive"])
def test_independent_projection(device: str, solver: str) -> None:
    """Compare disjoint position and momentum solves with full elimination.

    Args:
        device: Warp device alias.
        solver: Algorithm for the physical inertia response.
    """
    options = {"num_threads": 1} if device == "cpu" else {}
    runtime = _pinned_branches().prepare(
        backend="warp",
        device=device,
        num_worlds=5,
        dtype="float64",
        forward_dynamics_solver=solver,
        **options,
    )
    params = runtime.parameters()
    rng = np.random.default_rng(460)
    q = rng.normal(0.0, 0.02, (5, 6))
    q[0] = 0.0
    guess = runtime.state(
        params,
        q=runtime.import_arrays(q),
        v=runtime.import_arrays(rng.normal(0.0, 0.1, (5, 6))),
    )
    with patch(
        "soromox.execution.warp.constraints.projection.projection_blocks",
        return_value=None,
    ):
        reference = runtime.project_state(params, guess)
    result = runtime.project_state(params, guess)
    np.testing.assert_allclose(result.q.numpy(), reference.q.numpy(), atol=1.0e-12)
    np.testing.assert_allclose(result.v.numpy(), reference.v.numpy(), atol=1.0e-12)
    _, check = runtime.project_state(params, guess, max_iterations=1, errors="return")
    np.testing.assert_array_equal(check.code.numpy(), [0, 3, 3, 3, 3])
    if runtime.device.is_cuda:
        with wp.ScopedCapture(device=device) as capture:
            projected, check = runtime.project_state(params, guess, errors="return")
        guess.q.assign(q[::-1].copy())
        wp.capture_launch(capture.graph)
        check.raise_if_failed()
        np.testing.assert_allclose(
            projected.q.numpy(), reference.q.numpy()[::-1], atol=1.0e-12
        )


@pytest.mark.parametrize("solver", ["dense", "recursive"])
def test_projected_frame_reuse(device: str, solver: str) -> None:
    """Compare repeated projections to fresh steps after edits and graph replay.

    Args:
        device: CPU or CUDA test device.
        solver: Mechanical factorization to use.
    """
    model = floating_pin()
    runtime = model.prepare(
        backend="warp",
        device=device,
        num_worlds=3,
        dtype="float64",
        forward_dynamics_solver=solver,
    )
    params = runtime.parameters()
    initial = runtime.state(params)
    method = runtime.integrator(smx.LinearlyImplicitEuler(), dt=1e-4)
    method.rollout(params, initial, duration=3e-4)
    if device != "cpu":
        with wp.ScopedCapture(device=device) as capture:
            history, status = method.rollout(
                params, initial, duration=3e-4, errors="return"
            )
    # Change mass at identical coordinates and rates before changing geometry.
    for length, density, scale in (
        (0.2, 1000.0, 0.1),
        (0.2, 1250.0, 0.1),
        (0.201, 1250.0, -0.4),
        (0.2, 1000.0, 0.6),
    ):
        params[model.spec.root].length.fill_(length)
        params[model.spec.root].density.fill_(density)
        initial.v.assign(
            np.linspace(-scale, scale, initial.v.size).reshape(initial.v.shape)
        )
        if device == "cpu":
            history, status = method.rollout(
                params, initial, duration=3e-4, errors="return"
            )
        else:
            wp.capture_launch(capture.graph)
        status.raise_if_failed()
        reference = initial
        for _ in range(3):
            reference = method.step(params, reference)
        actual = history.continuation.state
        np.testing.assert_allclose(actual.q.numpy(), reference.q.numpy(), atol=1e-10)
        np.testing.assert_allclose(actual.v.numpy(), reference.v.numpy(), atol=1e-9)


def test_foreign_workspace(device: str) -> None:
    """Reject incompatible storage before looking up a constrained model.

    Args:
        device: CPU or CUDA test device.
    """
    other = floating_pin().prepare(backend="warp", device=device)
    runtime = floating_pin().prepare(backend="warp", device=device)
    params = runtime.parameters()
    with pytest.raises(ValueError, match="Workspace does not match the query"):
        runtime.forward_dynamics(
            params,
            runtime.state(params),
            workspace=allocate_workspace(other, "forward_dynamics"),
        )


@pytest.mark.parametrize("solver", ["dense", "recursive"])
def test_projected_impedance(device: str, solver: str) -> None:
    """Compare projected rollouts and fresh implicit steps after armature edits.

    Args:
        device: CPU or CUDA device.
        solver: Mechanical factorization for the rollout.
    """
    check_projected_impedance(
        lambda model: model.prepare(
            backend="warp",
            device=device,
            num_worlds=2,
            dtype="float64",
            forward_dynamics_solver=solver,
        ),
        lambda value: value.numpy(),
    )


@pytest.mark.parametrize("solver", ["dense", "recursive"])
def test_projected_inertia_lifetime(device: str, solver: str) -> None:
    """Check per-world reuse, rollback and restart in a prepared rollout.

    Args:
        device: CPU or CUDA test device.
        solver: Factorization for physical and implicit inertia.
    """
    model = floating_pin()
    runtime = model.prepare(
        backend="warp",
        device=device,
        num_worlds=2,
        num_threads=1 if device == "cpu" else None,
        dtype="float64",
        forward_dynamics_solver=solver,
    )
    params = runtime.parameters()
    state = runtime.state(params)
    q = state.q.numpy().copy()
    # One Newton correction suffices only in the first world.
    q[1, -1] = 14.0
    state.q.assign(q)
    method = runtime.integrator(
        smx.LinearlyImplicitEuler(), dt=1e-4, projection_max_iterations=1
    )
    reuse = wp.empty(2, dtype=int, device=device)
    constraints = runtime._ops.constraints
    forward = constraints.forward_dynamics

    def observe(*args: object, **kwargs: object) -> tuple:
        """Read the match before endpoint projection overwrites the flag.

        Args:
            *args: Forward dynamics inputs.
            **kwargs: Stage and solver options.

        Returns:
            The original response and diagnostics.
        """
        result = forward(*args, **kwargs)
        projected = commands.current_tables().projected_inertia
        commands.copy(reuse, projected.dynamics_workspace.reuse_inertia)
        return result

    with patch.object(constraints, "forward_dynamics", observe):
        result, status = method.rollout(params, state, duration=2e-4, errors="return")
    np.testing.assert_array_equal(status.code.numpy(), [0, 3])
    np.testing.assert_array_equal(reuse.numpy(), [1, 0])
    accepted = result.continuation.state.q.numpy()
    np.testing.assert_array_equal(accepted[1], q[1])
    binding = (
        method._scratch.cpu_bindings[False]
        if runtime.device.is_cpu
        else method._scratch.binding
    )
    projected = binding.rollout.sequences[0].tables.projected_inertia
    keys = projected.dynamics_workspace.projected_configuration
    np.testing.assert_array_equal(keys.numpy()[0], accepted[0])
    assert np.isnan(keys.numpy()[1, 0])

    # Resuming a failed world must preserve its rejected status.
    resumed, status = method.resume(
        result.continuation, params, duration=2e-4, errors="return"
    )
    np.testing.assert_array_equal(resumed.continuation.valid.numpy(), [True, False])
    assert np.isnan(keys.numpy()[1, 0])
    if runtime.device.is_cuda:
        with wp.ScopedCapture(device=device) as capture:
            _, status = method.rollout(params, state, duration=2e-4, errors="return")
        wp.capture_launch(capture.graph)
        np.testing.assert_array_equal(reuse.numpy(), [1, 0])
        state.q.assign(np.repeat(q[:1], 2, axis=0))
        wp.capture_launch(capture.graph)
        status.raise_if_failed()
        np.testing.assert_array_equal(reuse.numpy(), [1, 1])


def test_parallel_frame_response(device: str) -> None:
    """Compare compact CUDA paths to fused CPU motion across a fork.

    Args:
        device: Warp device alias.
    """
    if device == "cpu":
        pytest.skip("Parallel frame evaluation requires CUDA")
    model = mixed_rod_tree()
    _, spacer, branch = model.spec.links
    frames = (spacer.tip, branch.frame(fraction=0.65, offset_yz=(0.002, -0.001)))
    rng = np.random.default_rng(123)
    shape = (5, model.num_generalized_velocities)
    q = rng.normal(size=shape)
    v = rng.normal(size=shape)
    results = []
    for target in ("cpu", device):
        runtime = model.prepare(
            backend="warp", device=target, num_worlds=shape[0], dtype="float64"
        )
        params = runtime.parameters()
        state = runtime.state(
            params, q=runtime.import_arrays(q), v=runtime.import_arrays(v)
        )
        with patch.object(wp, "launch", wraps=wp.launch) as launches:
            values = [frame_response(params, state, frame) for frame in frames]
        if target == device:
            increment_launches = sum(
                call.args[0] is kernels.evaluate_increments_cuda_kernel
                for call in launches.call_args_list
            )
            assert increment_launches == len(frames)
        results.append([x.numpy() for rows in values for x in rows])
    for expected, actual in zip(*results, strict=True):
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-11)
