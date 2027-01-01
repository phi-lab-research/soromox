"""Independent checks of the original physical rows and generalized forces."""

from collections.abc import Callable

import numpy as np
import pytest

import soromox as smx
from soromox import NumericalError
from soromox import model as sm
from soromox.execution.arrays import State
from tests.cases.mechanisms import (
    compliant_arm,
    filtered_flexor,
    rotary_stage,
    uniform_rod,
)
from tests.execution.integration_cases import coupled_joints, rotor


def check_constraints(prepare: Callable, host: Callable) -> None:
    """Compare bilateral equations against the known two hinge geometry.

    Args:
        prepare: Backend binding for two double precision worlds.
        host: Native array conversion for assertions.
    """
    tree = compliant_arm()
    fixed = sm.world_frame.offset(sm.Transform(xyz=(0.9, 0, 0)))
    lock = sm.CoordinateConstraint(
        "elbow", tree.joints[1].coordinate(), 0.0, relation="equal"
    )
    for kind in ("point", "weld"):
        spec = tree.constrain(
            "bridge", fixed, tree.links[1].tip, kind=kind
        ).with_constraints(lock)
        runtime = prepare(spec.build())
        params = runtime.parameters()
        state = runtime.state(params)
        rows = runtime.constraint_equations(params, state)
        block = rows[spec.closures[0]]
        assert block.position_error.shape == (2, 3 if kind == "point" else 6)
        np.testing.assert_allclose(
            host(block.jacobian)[0, :3], [[0, 0], [0.9, 0], [0, -0.4]], atol=1e-12
        )
        result = runtime.constraint_dynamics(params, state)
        np.testing.assert_array_equal(host(result.rank), [2, 2])
        np.testing.assert_array_equal(
            host(result.num_dependent_rows), [2 if kind == "point" else 5] * 2
        )
        np.testing.assert_allclose(host(result.acceleration), 0, atol=1e-10)
        np.testing.assert_allclose(
            host(result.generalized_force), [[0, -0.8 * 9.81 * 0.2]] * 2, atol=1e-10
        )
        np.testing.assert_allclose(
            host(runtime.forward_dynamics(params, state)), 0, atol=1e-10
        )
        assert result.reactions[lock].shape == (2, 1)

    other = sm.CoordinateConstraint(
        "other", tree.joints[1].coordinate(), 0.2, relation="equal"
    )
    runtime = prepare(tree.with_constraints(other).build())
    params = runtime.parameters()
    state = runtime.state(params)
    projected = runtime.project_state(params, state, max_iterations=2)
    np.testing.assert_allclose(host(projected.q)[:, 1], 0.2)
    np.testing.assert_allclose(host(state.q), 0)
    runtime = prepare(tree.with_constraints(lock, other).build())
    params = runtime.parameters()
    with pytest.raises(NumericalError):
        runtime.project_state(params, runtime.state(params), max_iterations=2)
    # Diagonal compliance makes the solve invertible while the two
    # physical rows still prescribe the same tangent direction.
    regularized = runtime.constraint_dynamics(
        params, runtime.state(params), regularization=0.01
    )
    np.testing.assert_array_equal(host(regularized.rank), [1, 1])
    np.testing.assert_array_equal(host(regularized.num_dependent_rows), [1, 1])
    np.testing.assert_allclose(
        host(regularized.reactions[lock]),
        host(regularized.reactions[other]),
        rtol=1.0e-10,
    )
    np.testing.assert_allclose(
        host(regularized.acceleration)[:, 1:]
        + 0.01 * host(regularized.reactions[lock]),
        0.0,
        atol=1.0e-11,
    )


def check_constrained_steps(prepare: Callable, array: Callable, host: Callable) -> None:
    """Check activation, release and actuator memory with every fixed method.

    Args:
        prepare: Bind two worlds.
        array: Create native inputs.
        host: Convert outputs for independent checks.
    """
    tree = rotary_stage()
    stop = sm.CoordinateConstraint(
        "limit", tree.joints[1].coordinate(), 0.0, relation="upper"
    )
    runtime = prepare(tree.with_constraints(stop).build())
    params = runtime.parameters()
    before = runtime.state(params, v=array([[0.0, 1.0], [0.0, -1.0]]))
    after = runtime.project_state(params, before)
    # The impulse acts on the second coordinate only. The first momentum
    # is .064*v0 + .004*v1, hence v0 becomes 1/16 in the world that reaches the stop.
    np.testing.assert_allclose(
        host(after.v), [[1.0 / 16, 0.0], [0.0, -1.0]], atol=1.0e-10
    )
    # The free coordinate starts moving when the stop is reached. At 40%
    # of the step it receives 1/16 rad/s and travels for the remaining 60%.
    approaching = runtime.state(
        params, q=array([[0.0, -0.0004], [0.0, -0.002]]), v=array([[0.0, 1.0]])
    )
    for method in (smx.SemiImplicitEuler(), smx.LinearlyImplicitEuler(), smx.RK4()):
        solver = runtime.integrator(method, dt=0.001)
        endpoint = solver.step(params, approaching)
        np.testing.assert_allclose(
            host(endpoint.v), [[1 / 16, 0.0], [0.0, 1.0]], atol=1e-10
        )
        np.testing.assert_allclose(
            host(endpoint.q), [[0.0006 / 16, 0.0], [0.0, -0.001]], atol=1e-11
        )
    np.testing.assert_array_equal(
        host(runtime.constraint_dynamics(params, before).num_dependent_rows), [0, 0]
    )
    # Only the first input needs correction. The other world reaches its
    # stop midway through the third step, after two fully separated steps.
    initial = runtime.state(
        params, q=array([[0.0, 0.1], [0.0, -0.0025]]), v=array([[0.0, 1.0]])
    )
    solver = runtime.integrator(smx.LinearlyImplicitEuler(), dt=0.001)
    result = solver.rollout(params, initial, duration=0.004, save_dt=0.001)
    np.testing.assert_allclose(
        host(result.state.q)[:, :, 1],
        [[0.1, 0.0, 0.0, 0.0, 0.0], [-0.0025, -0.0015, -0.0005, 0.0, 0.0]],
        atol=1e-11,
    )
    end = result.continuation.state
    np.testing.assert_allclose(host(end.v), [[1 / 16, 0.0]] * 2, atol=1e-11)
    np.testing.assert_allclose(
        host(end.q)[:, 0], np.array([0.004, 0.0015]) / 16, atol=1e-11
    )
    np.testing.assert_array_equal(host(initial.q)[:, 1], [0.1, -0.0025])

    first_stop = sm.CoordinateConstraint(
        "first", tree.root_joint.coordinate(), 0.0, relation="upper"
    )
    coupled = prepare(tree.with_constraints(first_stop, stop).build())
    physical = coupled.parameters()
    together = coupled.state(
        physical, q=array([[-0.0004, -0.0004]]), v=array([[1.0, 1.0]])
    )
    rest = coupled.integrator(smx.SemiImplicitEuler(), dt=0.001).step(
        physical, together
    )
    np.testing.assert_allclose(host(rest.v), 0.0, atol=1e-10)
    np.testing.assert_allclose(host(rest.q), 0.0, atol=1e-10)
    # The second joint stops at 2 ms. Its sustained reaction accelerates
    # the base by 1/16 rad/s² and brings it to its own stop before 10 ms.
    drives = tuple(
        sm.ActuatorSpec(
            joint.name,
            transmission=sm.FixedRatioTransmission(joint.coordinate()),
            model=sm.DirectEffort(),
        )
        for joint in tree.joints
    )
    driven = prepare(
        tree.with_constraints(first_stop, stop).with_actuators(*drives).build()
    )
    physical = driven.parameters()
    initial = driven.state(
        physical, q=array([[-7e-6, -2.2e-5]]), v=array([[0.0, 0.01]])
    )
    control = driven.control(spin=array([[0.004]]), index=array([[0.004]]))
    rest = driven.integrator(smx.SemiImplicitEuler(), dt=0.01).step(
        physical, initial, control
    )
    np.testing.assert_allclose(host(rest.q), 0.0, atol=1e-12)
    np.testing.assert_allclose(host(rest.v), 0.0, atol=1e-12)
    # Opposing stops release one another. Each world hits at 0.2 and 0.6 ms,
    # in opposite orders. The second impulse acts for the last 0.4 ms.
    lower = sm.CoordinateConstraint(
        "lower", tree.root_joint.coordinate(), 0.0, relation="lower"
    )
    runtime = prepare(tree.with_constraints(lower, stop).build())
    params = runtime.parameters()
    initial = runtime.state(
        params,
        q=array([[0.0002, -0.0008], [0.00055, -0.0004]]),
        v=array([[-1.0, 2.0], [-1.0, 2.0]]),
    )
    for method in (smx.SemiImplicitEuler(), smx.LinearlyImplicitEuler(), smx.RK4()):
        solver = runtime.integrator(method, dt=0.001)
        end = solver.step(params, initial)
        np.testing.assert_allclose(
            host(end.v), [[1 / 16, 0.0], [0.0, -7 / 8]], atol=1e-10
        )
        np.testing.assert_allclose(
            host(end.q), [[0.000025, 0.0], [0.0, -0.00035]], atol=1e-11
        )
    spec = rotor().spec
    joint = spec.root_joint
    stop = sm.CoordinateConstraint("stop", joint.coordinate(), 0.0, relation="upper")
    runtime = prepare(spec.with_constraints(stop).build())
    params = runtime.parameters()
    x = runtime.state(params)
    command = runtime.control(motor=array([[1.0], [-1.0]]))
    for method in (
        smx.SemiImplicitEuler(),
        smx.LinearlyImplicitEuler(),
        smx.RK4(),
        smx.ExplicitRungeKutta(stages=((0.5,),), weights=(0.0, 1.0)),
    ):
        solver = runtime.integrator(method, dt=0.001)
        result = solver.rollout(params, x, command, duration=0.003, save_dt=0.001)
        end = result.continuation.state
        np.testing.assert_allclose(host(result.state.q)[0], 0.0, atol=1e-12)
        assert host(end.v)[1, 0] < 0
        memory = host(end.actuator_state)
        assert memory[0, 0] > 0
        np.testing.assert_allclose(memory[1], -memory[0])
        reaction = host(
            runtime.constraint_dynamics(params, end, command).reactions[stop]
        )
        np.testing.assert_allclose(reaction[:, 0], [memory[0, 0], 0.0], atol=1e-10)
        # A stop reached inside the step must release under separating torque.
        approaching = runtime.state(
            params,
            q=array([[-0.0004], [-0.002]]),
            v=array([[1.0]]),
            actuator_state=array([[-2.0]]),
        )
        away = runtime.control(motor=array([[-2.0]]))
        released = solver.step(params, approaching, away)
        remaining = 0.001 - 0.0008 / (1 + np.sqrt(1 - 0.0016))
        np.testing.assert_allclose(
            host(released.v)[:, 0], [-2 * remaining, 0.998], atol=1.0e-11
        )
        np.testing.assert_allclose(
            host(released.q)[0, 0], -(remaining**2), atol=1.0e-12
        )
        if runtime.backend == "warp" and runtime.device.is_cuda:
            initial = runtime.state(params)
            status = runtime.status()
            graph = solver.capture(params, initial, command, steps=3, status=status)
            graph.launch()
            status.raise_if_failed()
            for key, value in end._leaves.items():
                np.testing.assert_allclose(
                    host(initial._leaves[key]), host(value), atol=1e-12
                )

    for condition in (
        stop,
        sm.TransmissionCoordinateConstraint(
            "stop", spec.actuators[0], 0.0, relation="upper"
        ),
    ):
        runtime = prepare(spec.with_constraints(condition).build())
        params = runtime.parameters()
        x = runtime.state(params, actuator_state=array([[1.0], [-1.0]]))
        result = runtime.constraint_dynamics(params, x)
        np.testing.assert_allclose(
            host(result.acceleration), [[0.0], [-1.0]], atol=1e-10
        )
        np.testing.assert_allclose(
            host(result.reactions[condition]), [[1.0], [0.0]], atol=1e-10
        )
        # The first world violates the upper bound. The other moves freely.
        trial_state = runtime.state(
            params, q=array([[0.03], [-0.03]]), v=array([[0.3], [-0.3]])
        )
        projected = runtime.project_state(params, trial_state)
        np.testing.assert_allclose(host(projected.q), [[0.0], [-0.03]], atol=1e-11)
        np.testing.assert_allclose(host(projected.v), [[0.0], [-0.3]], atol=1e-11)


def check_four_bar(prepare: Callable, array: Callable, host: Callable) -> None:
    """Compare a planar four bar with independent reduced coordinates.

    Args:
        prepare: Bind two worlds.
        array: Convert the applied force.
        host: Convert the computed response.
    """

    def bar(name: str, tip: tuple[float, float, float]) -> sm.LinkSpec:
        """Build a unit bar with its centre halfway between pivots.

        Args:
            name: Bar name.
            tip: Distal pivot.

        Returns:
            Rigid link in the horizontal plane.
        """
        return sm.LinkSpec(
            name,
            mass=1.0,
            com=tuple(0.5 * x for x in tip),
            inertia_com=sm.diagonal_inertia(0.08, 0.08, 1.0 / 12),
            tip=tip,
        )

    ground = bar("ground", (1.0, 0.0, 0.0))
    left = bar("left", (0.0, 1.0, 0.0))
    top = bar("top", (1.0, 0.0, 0.0))
    right = bar("right", (0.0, 1.0, 0.0))
    tree = sm.ModelSpec(ground)
    for child, parent in ((left, ground.base), (top, left.tip), (right, ground.tip)):
        tree = tree.attach(
            child,
            parent=parent,
            joint=sm.JointSpec.revolute(child.name + "_pin", axis=(0, 0, 1)),
        )
    runtime = prepare(tree.constrain("pin", top.tip, right.tip, kind="point").build())
    params = runtime.parameters()
    state = runtime.state(params)
    force = array([[1.0, 0.0, 0.0]])
    result = runtime.constraint_dynamics(params, state, external_force=force)
    # Both cranks rotate together and the top bar translates. The effective
    # inertia is twice 1/3 for the cranks plus one for the translating bar.
    np.testing.assert_allclose(
        host(result.acceleration), [[0.6, -0.6, 0.6]] * 2, atol=1e-10
    )
    np.testing.assert_array_equal(host(result.rank), [2, 2])
    rows = runtime.constraint_equations(params, state)
    np.testing.assert_allclose(
        host(rows.apply_jacobian_transpose(result.reactions.values)),
        host(result.generalized_force),
        atol=1.0e-11,
    )
    np.testing.assert_allclose(
        host(rows.apply_jacobian(result.acceleration)), 0.0, atol=1.0e-11
    )
    velocity = np.array([1.0, -1.0, 1.0])
    np.testing.assert_allclose(
        host(result.generalized_force) @ velocity, 0.0, atol=1e-10
    )


def floating_pin() -> sm.Model:
    """Build a floating deformable rod with a pinned tip.

    Returns:
        Spatial model with four strain coordinates and a free root.
    """
    beam = uniform_rod("beam", 0.2)
    anchor = sm.world_frame.offset(sm.Transform(xyz=(0.2, 0.0, 0.0)))
    spec = sm.ModelSpec(beam, root_joint=sm.JointSpec.free()).constrain(
        "pin", anchor, beam.tip, kind="point"
    )
    return spec.build(
        spatial_discretization=sm.GVS.legendre(
            order=1, strain_components=("kappa_y", "kappa_z")
        )
    )


def check_floating_pin(prepare: Callable, host: Callable) -> None:
    """Compare a pin on a floating GVS rod to the full saddle point system.

    Args:
        prepare: Backend binding for two worlds.
        host: Array conversion for assertions.
    """
    model = floating_pin()
    runtime = prepare(model)
    params = runtime.parameters()
    velocity = np.linspace(-0.2, 0.3, 2 * model.num_generalized_velocities).reshape(
        2, -1
    )
    state = runtime.state(params, v=runtime.import_arrays(velocity))
    rows = runtime.constraint_equations(params, state).values
    jacobian = host(rows.jacobian)
    displaced = []
    for interval in (1e-5, -1e-5):
        q = runtime.retract_configuration(
            state.q, runtime.import_arrays(interval * velocity)
        )
        trial = runtime.state(params, q=q, v=state.v)
        displaced.append(
            host(runtime.constraint_equations(params, trial).values.velocity_error)
        )
    bias = (displaced[0] - displaced[1]) / 2e-5
    np.testing.assert_allclose(host(rows.acceleration_bias), bias, atol=2e-9)
    result = runtime.constraint_dynamics(params, state)
    mass = host(runtime.inertia_matrix(params, state))
    projected = runtime.project_state(params, state)
    response = np.linalg.solve(mass, jacobian.swapaxes(1, 2))
    impulse = np.linalg.solve(jacobian @ response, -jacobian @ velocity[..., None])
    expected = velocity + (response @ impulse)[..., 0]
    np.testing.assert_allclose(host(projected.v), expected, atol=1e-10)
    np.testing.assert_allclose(host(projected.q), host(state.q), atol=1e-12)
    force = -sum(
        host(getattr(runtime, name)(params, state))
        for name in ("coriolis_force", "gravity_force", "passive_force")
    )
    for w in range(2):
        matrix = np.block([[mass[w], -jacobian[w].T], [jacobian[w], np.zeros((3, 3))]])
        reference = np.linalg.solve(matrix, np.r_[force[w], -bias[w]])
        np.testing.assert_allclose(
            host(result.acceleration)[w], reference[:-3], rtol=1e-7, atol=3e-7
        )


def check_activation_order_products(
    prepare: Callable, array: Callable, host: Callable
) -> None:
    """Compare both sides of a change in activation order with momentum balance.

    Args:
        prepare: Bind two worlds with the selected backend.
        array: Create native inputs.
        host: Copy results for checking.
    """
    tree = rotary_stage()
    limits = (
        sm.CoordinateConstraint(
            "first", tree.joints[0].coordinate(), 0.0, relation="lower"
        ),
        sm.CoordinateConstraint(
            "second", tree.joints[1].coordinate(), 0.0, relation="upper"
        ),
    )
    runtime = prepare(tree.with_constraints(*limits).build())
    params = runtime.parameters()
    initial = runtime.state(
        params,
        q=array([[0.0004, -0.0008], [0.0004, -0.0008]]),
        v=array([[-1.0, 2.0], [-1.0, 2.0]]),
    )
    solver = runtime.integrator(smx.SemiImplicitEuler(), dt=0.001)
    query = solver.query("step", wrt=("state",))
    with pytest.raises(NumericalError, match="INVALID_DERIVATIVE"):
        query.linearize(params, initial)
    direction = initial.tangent(q=array([[-1.0, 0.0], [1.0, 0.0]]))
    for radius in (1e-5, 1e-6):
        averaged = query.smoothed_directional_derivative(
            params, initial, tangents={"state": direction}, radius=radius
        )
        # The velocity jump contributes its full magnitude, even though
        # the velocity is locally constant on each side of the switch.
        np.testing.assert_allclose(
            2 * radius * host(averaged.v),
            [[1 / 16, 7 / 8], [-1 / 16, -7 / 8]],
            atol=1e-10,
        )
    with pytest.raises(ValueError, match="radius"):
        query.smoothed_directional_derivative(
            params, initial, tangents={"state": direction}, radius=0
        )
    for offset in (1e-5, 1e-6):
        value, record = query.linearize_at_offset(
            params, initial, tangents={"state": direction}, offset=offset
        )
        with record:
            # The first stop changes the incident speed at the second.
            # Swapping their order changes which joint leaves its stop.
            np.testing.assert_allclose(
                host(value.v), [[1 / 16, 0.0], [0.0, -7 / 8]], atol=1e-10
            )
            tangent = record.jvp(state=direction)
            np.testing.assert_allclose(
                host(tangent.q), [[-1 / 16, 0.0], [0.0, 1.0]], atol=1e-9
            )
            adjoint = record.vjp(value.tangent(q=array([[1.0, 1.0], [1.0, 1.0]])))
            np.testing.assert_allclose(
                host(adjoint.state.q)[:, 0], [1 / 16, 1.0], atol=1e-9
            )

    # An unloaded resting stop can either release or carry a positive force.
    spec = rotor().spec
    stop = sm.CoordinateConstraint(
        "stop", spec.root_joint.coordinate(), 0.0, relation="upper"
    )
    runtime = prepare(spec.with_constraints(stop).build())
    params = runtime.parameters()
    rest = runtime.state(params)
    load = array([[0.0], [0.0]])
    force = runtime.query("forward_dynamics", wrt=("external_force",))
    with pytest.raises(NumericalError, match="INVALID_DERIVATIVE"):
        force.linearize(params, rest, external_force=load)
    direction_load = array([[1.0], [-1.0]])
    averaged_force = force.smoothed_directional_derivative(
        params,
        rest,
        external_force=load,
        tangents={"external_force": direction_load},
        radius=1e-5,
    )
    np.testing.assert_allclose(host(averaged_force), [[0.5], [-0.5]], atol=1e-10)
    _, record = force.linearize_at_offset(
        params,
        rest,
        external_force=load,
        tangents={"external_force": direction_load},
        offset=-1e-5,
    )
    with record:
        np.testing.assert_allclose(
            host(record.jvp(external_force=direction_load)), [[1.0], [0.0]], atol=1e-10
        )

    # v(t) = 1 - 2t touches the stop at t = 1/2 with zero speed.
    grazing = runtime.state(
        params, q=array([[-0.25]]), v=array([[1.0]]), actuator_state=array([[-2.0]])
    )
    step = runtime.integrator(smx.SemiImplicitEuler(), dt=1.0).query(
        "step", wrt=("state",)
    )
    with pytest.raises(NumericalError, match="INVALID_DERIVATIVE"):
        step.linearize(params, grazing, runtime.control(motor=array([[-2.0]])))


def check_repeated_activations(
    prepare: Callable, array: Callable, host: Callable
) -> None:
    """Check three distinct activations of two stops and both derivative products.

    Args:
        prepare: Bind two worlds with the selected backend.
        array: Create native input arrays.
        host: Copy results for assertions.
    """
    tree = rotary_stage()
    lower = sm.CoordinateConstraint(
        "lower", tree.root_joint.coordinate(), 0.0, relation="lower"
    )
    stop = sm.CoordinateConstraint(
        "upper", tree.joints[1].coordinate(), 0.0, relation="upper"
    )
    # A negative base acceleration brings the first world back to its
    # lower stop for a third activation.
    drives = tuple(
        sm.ActuatorSpec(
            joint.name,
            transmission=sm.FixedRatioTransmission(joint.coordinate()),
            model=sm.DirectEffort(),
        )
        for joint in tree.joints
    )
    runtime = prepare(
        tree.with_constraints(lower, stop).with_actuators(*drives).build()
    )
    params = runtime.parameters()
    initial = runtime.state(params, q=array([[0.2, -0.8]]), v=array([[-1.0, 2.0]]))
    control = runtime.control(
        spin=array([[-0.00768], [0.0]]), index=array([[-0.00048], [0.0]])
    )
    solver = runtime.integrator(smx.SemiImplicitEuler(), dt=2.0)
    end, status = solver.step(params, initial, control, errors="return")
    status.raise_if_failed()
    # After the base hits the lower stop, its sustained reaction transfers
    # the inward acceleration to the tool. The tool then releases the base.
    t1 = (np.sqrt(1 + 0.24 * 0.2) - 1) / 0.12
    speed = 1 - 0.12 * t1
    incident = np.sqrt(speed**2 - 0.24 * (0.8 - 2 * t1))
    t2 = t1 + (speed - incident) / 0.12
    u = incident / 16
    t3 = t2 + 2 * u / 0.12
    assert 0 < t1 < t2 < t3 < 2
    left = 2 - t3
    np.testing.assert_allclose(
        host(end.q), [[0, -u * left - 0.06 * left**2], [0.0875, 0.0]], atol=1e-10
    )
    np.testing.assert_allclose(
        host(end.v), [[0, -u - 0.12 * left], [1 / 16, 0.0]], atol=1e-10
    )
    du = 0.12 / (16 * incident)
    dt3 = -1 / incident + 2 * du / 0.12
    derivative = -du * left + (u + 0.12 * left) * dt3
    query = solver.query("step", wrt=("state",))
    direction = initial.tangent(q=array([[0.0, 1.0], [0.0, 0.0]]))
    value, linear = query.linearize(params, initial, control)
    with linear:
        tangent = linear.jvp(state=direction)
        np.testing.assert_allclose(host(tangent.q)[:, 1], [derivative, 0], atol=1e-9)
        gradient = linear.vjp(value.tangent(q=array([[0.0, 1.0], [0.0, 0.0]])))
        np.testing.assert_allclose(host(gradient.state.q)[0, 1], derivative, atol=1e-9)


def check_projection_momentum(prepare: Callable, host: Callable) -> None:
    """Check momentum balance and physical regularization at a small row.

    Args:
        prepare: Bind a two-world model in double precision.
        host: Copy native arrays for independent reference computations.
    """
    tree = rotary_stage()
    lock = sm.CoordinateConstraint(
        "lock", tree.joints[1].coordinate(), 0.0, relation="equal"
    )
    runtime = prepare(tree.with_constraints(lock).build())
    params = runtime.parameters()
    state = runtime.state(
        params, v=runtime.import_arrays(np.array([[0.0, 1.0], [0.0, -1.0]]))
    )
    projected = runtime.project_state(params, state)
    inertia = host(runtime.inertia_matrix(params, state))
    impulse = np.einsum("wij,wj->wi", inertia, host(projected.v) - host(state.v))
    np.testing.assert_allclose(impulse[:, 0], 0.0, atol=1.0e-12)
    np.testing.assert_allclose(host(projected.v)[:, 1], 0.0, atol=1.0e-12)

    tree = compliant_arm()
    runtime = prepare(
        tree.constrain("pin", sm.world_frame, tree.links[1].tip, kind="point").build()
    )
    params = runtime.parameters()
    state = runtime.state(
        params, q=runtime.import_arrays(np.array([[1.0e-9, 0.0], [0.0, 0.0]]))
    )
    rows = runtime.constraint_equations(params, state).values
    result = runtime.constraint_dynamics(params, state, regularization=0.01)
    residual = np.einsum("wij,wj->wi", host(rows.jacobian), host(result.acceleration))
    np.testing.assert_allclose(
        residual + 0.01 * host(result.reactions.values), 0.0, atol=1.0e-11
    )


def check_projection_budget(prepare: Callable, host: Callable) -> None:
    """Exercise independent convergence, input validation and velocity correction.

    Args:
        prepare: Bind a double precision model in two worlds.
        host: Copy native arrays for assertions.
    """
    tree = compliant_arm()
    anchor = sm.world_frame.offset(sm.Transform(xyz=(0.9, 0.0, 0.0)))
    runtime = prepare(
        tree.constrain("pin", anchor, tree.links[1].tip, kind="point").build()
    )
    params = runtime.parameters()
    guess = runtime.state(
        params,
        q=runtime.import_arrays(np.array([[0.0, 0.0], [0.2, 0.0]])),
        v=runtime.import_arrays(np.ones((2, 2))),
    )
    for limit in (False, 0, 2.5):
        with pytest.raises(ValueError, match="max_iterations"):
            runtime.project_state(params, guess, max_iterations=limit)
    for tolerance in (-1.0, 0.0, np.inf, np.nan):
        with pytest.raises(ValueError, match="tolerance"):
            runtime.project_state(params, guess, tolerance=tolerance)
    _, status = runtime.project_state(params, guess, max_iterations=1, errors="return")
    np.testing.assert_array_equal(host(status.code), [0, 3])
    limited = runtime.integrator(
        smx.LinearlyImplicitEuler(), dt=1e-4, projection_max_iterations=1
    )
    rollout, status = limited.rollout(params, guess, duration=3e-4, errors="return")
    np.testing.assert_array_equal(host(status.code), [0, 3])
    end = rollout.continuation.state
    np.testing.assert_array_equal(host(end.q)[1], host(guess.q)[1])
    np.testing.assert_array_equal(host(end.v)[1], host(guess.v)[1])
    np.testing.assert_allclose(host(end.time)[:, 0], [3e-4, 0.0], atol=1e-14)
    loose = runtime.project_state(params, guess, max_iterations=1, tolerance=0.01)
    assert abs(host(loose.q)[1, 0]) > 1.0e-6
    result = runtime.project_state(params, guess)
    np.testing.assert_allclose(host(result.q), 0.0, atol=2.0e-11)
    np.testing.assert_allclose(host(result.v), 0.0, atol=2.0e-11)
    np.testing.assert_allclose(host(guess.q)[1, 0], 0.2)


def check_projected_impedance(prepare: Callable, host: Callable) -> None:
    """Check that projection retains armature once and adds fresh implicit terms.

    Args:
        prepare: Bind two double precision worlds.
        host: Convert a native array to NumPy.
    """
    tree = coupled_joints().spec
    lock = sm.CoordinateConstraint(
        "lock", tree.joints[1].coordinate(), 0.2, relation="equal"
    )
    runtime = prepare(tree.with_constraints(lock).build())
    params = runtime.parameters()
    method = runtime.integrator(smx.LinearlyImplicitEuler(), dt=0.002)
    initial = runtime.state(
        params,
        q=runtime.import_arrays(np.array([[0.2, 0.2], [0.5, 0.2]])),
        v=runtime.import_arrays(np.array([[0.1, -0.2], [-0.8, 0.3]])),
    )
    for armature in (0.01, 0.08):
        fields = params.at[tree.joints[0]].set(
            armature=runtime.import_arrays(np.array([armature, armature * 2]))
        )
        rollout = method.rollout(fields, initial, duration=0.006)
        expected = initial
        for _ in range(3):
            expected = method.step(fields, expected)
        actual = rollout.continuation.state
        np.testing.assert_allclose(
            host(actual.q), host(expected.q), rtol=1e-10, atol=1e-11
        )
        np.testing.assert_allclose(
            host(actual.v), host(expected.v), rtol=1e-10, atol=1e-11
        )


def check_transmission_bias(backend: str, device: str, host: Callable) -> None:
    """Compare signed routed accelerations with differences of physical rates.

    Args:
        backend: Native numerical backend.
        device: CPU or CUDA device.
        host: Copy a result to NumPy.
    """
    spec = filtered_flexor()
    link = spec.root
    chord = sm.Span(sm.world_frame.offset(sm.Transform(xyz=(0.0, 0.12, 0.0))), link.tip)
    cable = sm.ActuatorSpec(
        "cable", transmission=sm.Pushrod(chord), model=sm.DirectEffort()
    )
    winding = sm.Span(
        link.frame(fraction=0.0, offset_yz=(0.003, 0)),
        link.frame(fraction=1.0, offset_yz=(0.003, 0)),
        routing=sm.routing.PrescribedPath.helical(radius=0.003, turns=2.0),
    )
    tendon = sm.ActuatorSpec(
        "wound", transmission=sm.Tendon(winding), model=sm.DirectEffort()
    )
    spec = spec.with_actuators(cable, tendon).with_constraints(
        sm.TransmissionCoordinateConstraint("extension", cable, 0.0, relation="equal"),
        sm.TransmissionCoordinateConstraint("winding", tendon, 0.0, relation="upper"),
    )
    model = spec.build(
        spatial_discretization=sm.GVS.legendre(
            order=1, strain_components=("kappa_y", "kappa_z")
        )
    )
    runtime = model.prepare(backend=backend, device=device, dtype="float64")
    p = runtime.parameters()
    q = np.array([[0.3, -0.4, 0.1, 0.2]])
    v = np.array([[-3.0, 2.0, 1.0, -1.0]])

    def state(dt: float) -> State:
        """Advance the modal coordinates along the test velocity.

        Args:
            dt: Signed time displacement in seconds.

        Returns:
            State at the displaced coordinates with constant velocity.
        """
        return runtime.state(
            p, q=runtime.import_arrays(q + dt * v), v=runtime.import_arrays(v)
        )

    bias = host(runtime.constraint_equations(p, state(0.0)).values.acceleration_bias)
    rates = [host(runtime.transmission_rates(p, state(dt))) for dt in (1e-5, -1e-5)]
    reference = (rates[0] - rates[1]) * np.array([[1.0, -1.0]]) / 2e-5
    np.testing.assert_allclose(bias, reference, rtol=1e-7, atol=1e-10)
    assert np.all(np.abs(bias) > 1e-9)
