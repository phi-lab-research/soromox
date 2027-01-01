"""Shared integration checks for actuators, passive forces and open trees."""

from collections.abc import Callable
from dataclasses import replace
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

import soromox as smx
import soromox.model as sm
from soromox.execution import Parameters, State
from soromox.execution.integration import Continuation, Rollout
from tests.cases.mechanisms import (
    floating_rod_with_payload,
    mixed_tree,
    rotary_stage,
    uniform_rod,
)


def rotor():
    """Build a unit inertia rotor.

    Returns:
        Mechanism satisfying q'=v, v'=z, z'=(u-z)/0.02.
    """
    body = sm.LinkSpec(
        "rotor",
        mass=1.0,
        com=(0, 0, 0),
        inertia_com=sm.diagonal_inertia(1.0, 1.0, 1.0),
        tip=(1, 0, 0),
    )
    axle = sm.JointSpec.revolute("axle", axis=(0, 0, 1))
    drive = sm.ActuatorSpec(
        "motor",
        transmission=sm.FixedRatioTransmission(axle.coordinate()),
        model=sm.DirectEffort(),
        command_filter=sm.FirstOrderFilter(time_constant=0.02),
    )
    return sm.ModelSpec(body, root_joint=axle, actuators=[drive]).build()


def check_rollout(result, host, *, sample_time, end_time):
    """Check a single saved sample and the independent restart clock.

    Args:
        result: Trajectory returned by rollout or resume for two worlds.
        host: Device to NumPy conversion.
        sample_time: Expected absolute time of the saved sample.
        end_time: Expected absolute time of the accepted endpoint.
    """
    assert isinstance(result, Rollout)
    assert isinstance(result.continuation, Continuation)
    assert result.times.shape == (2, 1)
    np.testing.assert_allclose(host(result.times), sample_time)
    np.testing.assert_allclose(host(result.state.time), sample_time)
    np.testing.assert_allclose(host(result.continuation.state.time), end_time)


def check_steps(run, array, host):
    """Compare the fixed schemes with the analytic response at one time constant.

    Args:
        run: Prepared rotor with two worlds.
        array: Native constructor.
        host: Device to NumPy conversion.
    """
    params = run.parameters()
    x = run.state(params)
    control = run.control(motor=array([[1.0], [2.0]]))
    # Velocity changes during the first step only if the filter starts charged.
    charged = run.state(params, v=array([[0.5]]), actuator_state=array([[0.25]]))
    explicit = smx.ExplicitRungeKutta(stages=(), weights=(1.0,))
    for method, position in (
        (explicit, 0.005),
        (smx.SemiImplicitEuler(), 0.005025),
        (smx.LinearlyImplicitEuler(), 0.005025),
    ):
        solver = run.integrator(method, dt=0.01)
        direct = solver.step(params, charged, control)
        endpoint = solver.rollout(
            params, charged, control, duration=0.01
        ).continuation.state
        for result in (direct, endpoint):
            np.testing.assert_allclose(host(result.q), position)
            np.testing.assert_allclose(host(result.v), 0.5025)
            np.testing.assert_allclose(host(result.actuator_state), [[0.625], [1.125]])
            np.testing.assert_allclose(host(result.time), 0.01)
    np.testing.assert_allclose(host(charged.actuator_state), 0.25)
    expected = np.array(
        [0.02**2 * (0.5 - np.exp(-1)), 0.02 * np.exp(-1), 1 - np.exp(-1)]
    )
    for method in (smx.SemiImplicitEuler(), smx.RK4()):
        errors = []
        for n in (80, 160):
            solver = run.integrator(method, dt=0.02 / n)
            result = solver.rollout(params, x, control, duration=0.02, save_dt=0.001)
            assert result.times.shape == (2, 21)
            assert result.continuation.solver_state is None
            final = result.continuation.state
            values = np.hstack(
                [host(field) for field in (final.q, final.v, final.actuator_state)]
            )
            np.testing.assert_allclose(values[1], 2 * values[0], rtol=1e-10)
            errors.append(np.abs(values[0] - expected))
        assert np.all(
            errors[1]
            < errors[0] * (0.6 if isinstance(method, smx.SemiImplicitEuler) else 0.1)
        )
    first = solver.rollout(params, x, control, duration=0.01, save_at=[0.005])
    second = solver.resume(first.continuation, params, control, duration=0.01)
    np.testing.assert_allclose(
        host(second.continuation.state.q), host(final.q), atol=1e-14
    )
    check_rollout(first, host, sample_time=0.005, end_time=0.01)
    check_rollout(second, host, sample_time=0.02, end_time=0.02)
    for dt in (0, -1.0, float("nan")):
        with pytest.raises(ValueError):
            run.integrator(smx.RK4(), dt=dt)
    with pytest.raises(ValueError):
        solver.rollout(params, x, duration=0.01, save_at=[0.00001])
    bad = run.control(motor=array([[1.0], [np.nan]]))
    out = run.allocate_state() if run.backend == "warp" else None
    next_state, status = solver.step(params, x, bad, out=out, errors="return")
    if out is not None:
        assert next_state is out
    assert host(status.code)[1] != 0
    np.testing.assert_allclose(host(next_state.time)[:, 0], [solver.dt, 0])
    for field in next_state._leaves.values():
        np.testing.assert_array_equal(host(field)[1], 0.0)


def midpoint() -> smx.ExplicitRungeKutta:
    """Build a two stage explicit method.

    Returns:
        Method using the midpoint rate for all continuous fields.
    """
    return smx.ExplicitRungeKutta(stages=((0.5,),), weights=(0.0, 1.0))


def check_custom_method(run, array, host):
    """Test a user method and a weighted three-stage formula on the rotor.

    Args:
        run: Two worlds in double precision.
        array: Convert nested lists to native arrays.
        host: Return values for comparison with NumPy.
    """
    params = run.parameters()
    state = run.state(params)
    control = run.control(motor=array([[1.0], [2.0]]))
    method = midpoint()
    assert isinstance(method, smx.IntegrationMethod)
    solver = run.integrator(method, dt=0.01)
    assert isinstance(solver, smx.Integrator)
    backend = run._ops.integration
    with patch.object(backend, "combine", wraps=backend.combine) as combine:
        first = solver.step(params, state, control)
    np.testing.assert_allclose(
        [call.kwargs["elapsed"] for call in combine.call_args_list], [0.005, 0.01]
    )
    np.testing.assert_allclose(host(first.actuator_state), [[0.375], [0.75]])
    np.testing.assert_allclose(host(first.v), [[0.0025], [0.005]])
    np.testing.assert_allclose(host(first.q), 0)
    split = solver.rollout(params, state, control, duration=0.01, save_at=[0.0])
    rest = solver.resume(split.continuation, params, control, duration=0.01)
    second = solver.step(params, first, control)
    for name in ("q", "v", "actuator_state", "time"):
        np.testing.assert_allclose(
            host(getattr(rest.continuation.state, name)), host(getattr(second, name))
        )
    # Kutta's third-order method has a negative trial coefficient and
    # weights on all stages. Check against the cubic Taylor polynomial.
    kutta = run.integrator(
        smx.ExplicitRungeKutta(
            stages=((0.5,), (-1.0, 2.0)), weights=(1 / 6, 2 / 3, 1 / 6)
        ),
        dt=0.01,
    )
    final = kutta.rollout(params, state, control, duration=0.01).continuation.state
    np.testing.assert_allclose(
        host(final.actuator_state)[:, 0],
        np.array([1, 2]) * (0.5 - 0.5**2 / 2 + 0.5**3 / 6),
    )
    np.testing.assert_allclose(
        host(final.q)[:, 0], np.array([1, 2]) * 0.01**3 / (6 * 0.02)
    )
    # A four-stage method can have different weights from classical RK4.
    three_eighths = run.integrator(
        smx.ExplicitRungeKutta(
            stages=((1 / 3,), (-1 / 3, 1.0), (1.0, -1.0, 1.0)),
            weights=(1 / 8, 3 / 8, 3 / 8, 1 / 8),
        ),
        dt=0.01,
    )
    trial = three_eighths.step(params, state, control)
    np.testing.assert_allclose(
        host(trial.actuator_state)[:, 0],
        np.array([1, 2]) * (1 - (1 - 0.5 + 0.5**2 / 2 - 0.5**3 / 6 + 0.5**4 / 24)),
    )
    with pytest.raises(smx.UnsupportedQueryError):
        run.integrator(object(), dt=0.01)
    incomplete = SimpleNamespace(bind=lambda runtime, *, dt: object())
    with pytest.raises(TypeError, match="step, rollout and resume"):
        run.integrator(incomplete, dt=0.01)
    with pytest.raises(ValueError, match="coefficients"):
        smx.ExplicitRungeKutta(stages=((1, 0),), weights=(0, 1))
    with pytest.raises(ValueError, match="coefficients"):
        smx.ExplicitRungeKutta(stages=((np.nan,),), weights=(0.0, 1.0))
    with pytest.raises(ValueError, match="weight"):
        smx.ExplicitRungeKutta(stages=(), weights=(np.inf,))
    with pytest.raises(ValueError, match="weight"):
        smx.ExplicitRungeKutta(stages=((0.5,),), weights=(0.5, 0.6))


def check_implicit_oscillator(
    run: smx.ModelRuntime, array: Callable, host: Callable[[Any], np.ndarray]
) -> None:
    """Check the scalar backward Euler solution and derivatives of a filtered rotor.

    Args:
        run: Two unit rotors with independent worlds.
        array: Native array constructor.
        host: Read a native array as NumPy.
    """
    model = run.models[0]
    axle = model.spec.root_joint
    h = 0.01
    stepper = run.integrator(smx.LinearlyImplicitEuler(), dt=h)
    params = run.parameters()
    state = run.state(
        params, q=array([[0.3]]), v=array([[0.5]]), actuator_state=array([[0.25]])
    )
    control = run.control(motor=array([[1.0], [2.0]]))
    stiffness = np.array([100.0, 100000.0])
    damping = np.array([2.0, 10.0])
    fields = params.at[axle].set(
        stiffness=array(stiffness), damping=array(damping), rest=array([0.1])
    )
    inertia = 1 + h * damping + h**2 * stiffness
    expected = (0.5 + h * (0.25 - 0.2 * stiffness)) / inertia
    result = stepper.rollout(fields, state, control, duration=h).continuation.state
    np.testing.assert_allclose(host(result.v)[:, 0], expected)
    np.testing.assert_allclose(host(result.q)[:, 0], 0.3 + h * expected)
    np.testing.assert_allclose(host(result.actuator_state), [[0.625], [1.125]])
    unforced = stepper.rollout(params, state, control, duration=h).continuation.state
    np.testing.assert_allclose(host(unforced.v), 0.5025)
    np.testing.assert_allclose(
        host(run.forward_dynamics(fields, state))[:, 0],
        0.25 - 0.2 * stiffness - 0.5 * damping,
    )

    seed = array([[1.0], [1.0]])
    eps = 1e-6

    def perturbed(delta: float) -> np.ndarray:
        """Read the perturbed velocity.

        Args:
            delta: Initial angle perturbation.

        Returns:
            Final velocity per world.
        """
        shifted = state.at.set(q=array([[0.3 + delta]]))
        return host(stepper.step(fields, shifted, control).v)[:, 0]

    difference = (perturbed(eps) - perturbed(-eps)) / (2 * eps)
    for mode in ("mixed", "autodiff"):
        query = stepper.query(
            "step",
            derivative_mode=mode,
            wrt=("state", model.parameters[axle].stiffness),
        )
        y, linear = query.linearize(fields, state, control)
        with linear:
            tangent = linear.jvp(state=state.tangent(q=seed))
            gradient = linear.vjp(y.tangent(v=seed))
            np.testing.assert_allclose(host(tangent.v)[:, 0], difference, rtol=1e-8)
            np.testing.assert_allclose(
                host(gradient.state.q)[:, 0], -h * stiffness / inertia
            )
            np.testing.assert_allclose(host(gradient.state.v)[:, 0], 1 / inertia)
            np.testing.assert_allclose(
                host(gradient.params[axle].stiffness),
                -h * (0.2 + h * expected) / inertia,
                rtol=1e-8,
            )


def check_stiff_rod(
    run: smx.ModelRuntime,
    array: Callable,
    host: Callable[[Any], np.ndarray],
) -> None:
    """Compare a large axial step and refinement against a harmonic oscillator.

    Args:
        run: Single axial rod in double precision.
        array: Native array constructor.
        host: Read a native array as NumPy.
    """
    link = run.models[0].spec.root
    params = run.parameters()
    state = run.state(params, q=array([[0.01]]))
    omega = np.sqrt(3 * link.material.young_modulus / link.density) / link.length
    dt = 3 / omega
    # h omega > 2 lies outside the stable range of the explicit spring kick.
    stepper = run.integrator(smx.LinearlyImplicitEuler(), dt=dt)
    trajectory = stepper.rollout(params, state, duration=4 * dt, save_dt=dt).state
    energy = host(trajectory.q) ** 2 + (host(trajectory.v) / omega) ** 2
    np.testing.assert_allclose(energy[0, :, 0], 1e-4 * 0.1 ** np.arange(5))
    seed = array([[1.0]])
    for mode in ("mixed", "autodiff"):
        query = stepper.query("step", derivative_mode=mode, wrt=("state",))
        endpoint, linear = query.linearize(params, state, run.control())
        with linear:
            tangent = linear.jvp(state=state.tangent(q=seed))
            gradient = linear.vjp(endpoint.tangent(v=seed))
            np.testing.assert_allclose(host(tangent.v), -dt * omega**2 / 10)
            np.testing.assert_allclose(host(gradient.state.q), host(tangent.v))
            np.testing.assert_allclose(host(gradient.state.v), 0.1)
    errors = []
    for count in (16, 32):
        stepper = run.integrator(smx.LinearlyImplicitEuler(), dt=1 / (count * omega))
        end = stepper.rollout(params, state, duration=1 / omega).continuation.state
        errors.append(
            np.linalg.norm(
                [
                    host(end.q).item() - 0.01 * np.cos(1.0),
                    host(end.v).item() / omega + 0.01 * np.sin(1.0),
                ]
            )
        )
    assert 0.45 < errors[1] / errors[0] < 0.55


def check_implicit_mechanism(
    run: smx.ModelRuntime,
    array: Callable,
    host: Callable[[Any], np.ndarray],
    compile_query: Callable,
    single: smx.ModelRuntime | None = None,
) -> None:
    """Compare a step with independent public operators on a tree or floating rod.

    Args:
        run: One double precision world.
        array: Native array constructor.
        host: Read a native array as NumPy.
        compile_query: Compile the combined evaluation on JAX.
        single: Optional single precision runtime for the same model.
    """
    h = 0.002
    params = run.parameters()
    state = run.state(params)
    v = np.linspace(-0.15, 0.2, state.v.shape[1])[None, :]
    state = state.at.set(q=run.retract_configuration(state.q, array(v)), v=array(v))
    stepper = run.integrator(smx.LinearlyImplicitEuler(), dt=h)

    @compile_query
    def evaluate(p: Parameters, x: State) -> tuple:
        """Collect reference matrices and the actual endpoint.

        Args:
            p: Parameters for the test model.
            x: Input configuration and velocities.

        Returns:
            Inertia and forces, stiffness, damping and the accepted step.
        """
        return (
            run.dynamics_terms(p, x, errors="return")[0],
            run.stiffness_matrix(p, x, errors="return")[0],
            run.damping_matrix(p, x, errors="return")[0],
            stepper.step(p, x, errors="return")[0],
        )

    terms, k, d, result = evaluate(params, state)
    mass, stiffness, damping = host(terms.inertia_matrix)[0], host(k)[0], host(d)[0]
    force = -sum(
        host(field)[0]
        for field in (terms.coriolis_force, terms.gravity_force, terms.passive_force)
    )
    dv = np.linalg.solve(
        mass + h * damping + h**2 * stiffness, h * (force - h * stiffness @ v[0])
    )
    velocity = v + dv
    position = run.retract_configuration(state.q, array(h * velocity))
    np.testing.assert_allclose(host(result.v), velocity, rtol=1e-8, atol=1e-9)
    np.testing.assert_allclose(host(result.q), host(position), rtol=1e-8, atol=1e-10)
    if single is not None:
        # Assemble the reference in double precision. Rounding a poorly
        # conditioned mass matrix before the solve can dominate the error.
        fields = single.parameters()
        initial = single.state(
            fields,
            q=single.import_arrays(host(state.q).astype(np.float32)),
            v=single.import_arrays(v.astype(np.float32)),
        )
        solver = single.integrator(smx.LinearlyImplicitEuler(), dt=h)

        @compile_query
        def advance(p: Parameters, x: State) -> State:
            """Advance the same mechanism in single precision.

            Args:
                p: Physical parameters.
                x: Initial state.

            Returns:
                State at the end of one accepted step.
            """
            return solver.step(p, x, errors="return")[0]

        actual = advance(fields, initial)
        np.testing.assert_allclose(host(actual.v), velocity, rtol=2e-4, atol=2e-5)
        # Check the configuration update independently of the velocity solve.
        # The accepted velocity error propagates into q with a factor of h,
        # even when the step nearly cancels the initial coordinate.
        expected_q = run.retract_configuration(
            array(host(initial.q).astype(np.float64)),
            array(h * host(actual.v).astype(np.float64)),
        )
        eps = np.finfo(np.float32).eps
        np.testing.assert_allclose(
            host(actual.q), host(expected_q), rtol=2 * eps, atol=eps
        )


def coupled_joints() -> sm.Model:
    """Build two scalar joints with off-diagonal impedance.

    Returns:
        A mechanism whose passive response couples two elimination blocks.
    """
    spec = rotary_stage()
    return spec.with_passive_elements(
        sm.CoordinateImpedance(
            "coupling",
            coordinates=tuple(j.coordinate() for j in spec.joints),
            rest=(0.1, -0.2),
            stiffness=((9.0, 3.0), (3.0, 6.0)),
            damping=((2.0, -1.0), (-1.0, 2.0)),
        )
    ).build()


def coupled_tree(*, coupled: bool = True) -> sm.Model:
    """Mount two rigid branches on a bending trunk.

    Args:
        coupled: Connect the branches with two overlapping differential springs.

    Returns:
        Tree with one independent coupling direction and distinct rest positions.
    """
    trunk = uniform_rod("trunk", 0.18)
    spec = sm.ModelSpec(trunk, gravity=(0.0, -9.81, 0.0))
    joints = tuple(
        sm.JointSpec.revolute(name, axis=(0.0, 0.0, 1.0)) for name in ("a", "b")
    )
    for joint, mass in zip(joints, (0.05, 0.08), strict=True):
        link = sm.LinkSpec(
            f"branch_{joint.name}",
            mass=mass,
            com=(0.04, 0.0, 0.0),
            inertia_com=sm.diagonal_inertia(1e-5, 4e-5, 4e-5),
            tip=(0.08, 0.0, 0.0),
        )
        spec = spec.attach(link, joint=joint, parent=trunk.frame(fraction=0.8))
    if coupled:
        differential = np.array([[1.0, -1.0], [-1.0, 1.0]])
        spec = spec.with_passive_elements(
            sm.CoordinateImpedance(
                "spring",
                coordinates=tuple(j.coordinate() for j in joints),
                rest=(0.12, -0.1),
                stiffness=6.5 * differential,
                damping=0.09 * differential,
            ),
            sm.CoordinateImpedance(
                "return",
                coordinates=tuple(j.coordinate() for j in reversed(joints)),
                rest=(0.03, 0.15),
                stiffness=0.8 * differential,
                damping=0.01 * differential,
            ),
        )
    return spec.build(
        spatial_discretization={
            trunk: sm.GVS.legendre(order=1, strain_components=("kappa_z",))
        }
    )


def check_coupled_products(
    run: smx.ModelRuntime, array: Callable, host: Callable
) -> None:
    """Differentiate a coupled solve across reuse of the primal workspace.

    Args:
        run: Mechanism with two coupled coordinates.
        array: Native input constructor.
        host: Read an array for comparison.
    """
    params = run.parameters()
    state = run.state(params, q=array([[0.15, -0.03]]), v=array([[0.2, 0.4]]))
    direction = array([[1.0, -0.5]])
    seed = array([[0.25, 0.8]])
    method = smx.LinearlyImplicitEuler()
    original = run.integrator(method, dt=0.02)
    stepper = replace(original, dt=0.1)
    expected = run.integrator(method, dt=0.1).step(params, state)
    np.testing.assert_allclose(host(stepper.step(params, state).v), host(expected.v))
    for mode in ("mixed", "autodiff"):
        query = stepper.query("step", derivative_mode=mode, wrt=("state",))
        y, linear = query.linearize(params, state, run.control())
        with linear:
            eps = 1e-6
            velocities = []
            for sign in (-1, 1):
                q = array(host(state.q) + sign * eps * host(direction))
                velocities.append(host(stepper.step(params, state.at.set(q=q)).v))
            difference = (velocities[1] - velocities[0]) / (2 * eps)
            tangent = linear.jvp(state=state.tangent(q=direction))
            gradient = linear.vjp(y.tangent(v=seed))
            np.testing.assert_allclose(
                host(tangent.v), difference, rtol=1e-7, atol=1e-8
            )
            np.testing.assert_allclose(
                host(gradient.state.q) @ host(direction).T,
                difference @ host(seed).T,
                rtol=1e-7,
                atol=1e-8,
            )


def check_linearly_implicit_euler(
    backend: str,
    device: str,
    solver: str,
    case: str,
    host: Callable[[Any], np.ndarray],
    compile_query: Callable = lambda f: f,
) -> None:
    """Run the same passive integration cases on both numerical backends.

    Args:
        backend: Backend to prepare.
        device: Execution device.
        solver: Factorization of the effective matrix.
        case: Mechanism or capability check.
        host: Copy a native array to NumPy.
        compile_query: Optional transformation for expensive reference queries.
    """

    def prepare(model: sm.Model, dtype: str = "float64") -> smx.ModelRuntime:
        """Bind the selected mechanism.

        Args:
            model: Discretized mechanism.
            dtype: Runtime precision.

        Returns:
            A single world or two oscillator instances.
        """
        return model.prepare(
            backend=backend,
            device=device,
            dtype=dtype,
            forward_dynamics_solver=solver,
            num_worlds=2 if case == "oscillator" else 1,
        )

    def array(values: Any) -> Any:
        """Import a host operand.

        Args:
            values: Values in world order.

        Returns:
            A native array in the runtime precision.
        """
        return run.import_arrays(np.asarray(values, dtype=np.float64))

    if case == "oscillator":
        run = prepare(rotor())
        check_implicit_oscillator(run, array, host)
    elif case == "rod":
        run = prepare(axial_rod())
        check_stiff_rod(run, array, host)
    else:
        run = prepare(_IMPLICIT_MECHANISMS[case]())
        single = (
            prepare(run.models[0], "float32")
            if case in ("coupling", "branches", "brace", "compound")
            else None
        )
        check_implicit_mechanism(run, array, host, compile_query, single)
        if case == "brace":
            check_brace_loads(run, array, host, compile_query)
        if case in ("coupling", "brace", "local_modes", "compound"):
            check_coupled_products(run, array, host)
        if case == "compound_tree":
            check_compound_tangent(run, array, host)
        if case in ("local_modes", "clipped_cells", "compound"):
            method = run.integrator(smx.LinearlyImplicitEuler(), dt=0.002)
            assert method._impedance_decomposition(run.models[0]) is None
        if case == "branches" and solver == "recursive":
            model = run.models[0]
            stepper = run.integrator(smx.LinearlyImplicitEuler(), dt=0.002)
            assert (
                stepper._impedance_decomposition(model).impedance_factor.shape[0] == 1
            )


def axial_rod() -> sm.Model:
    """Build a rod with one axial mode.

    Returns:
        Fixed rod without gravity or external loads.
    """
    link = uniform_rod("rod", 0.2)
    return sm.ModelSpec(link, gravity=(0, 0, 0)).build(
        spatial_discretization=sm.GVS.legendre(order=0, strain_components=("sigma_x",))
    )


def braced_rod() -> sm.Model:
    """Couple a bending coefficient to the preceding hinge in reverse order.

    Returns:
        Two coordinates with overlapping diagonal and coupled elements.
    """
    beam = uniform_rod("beam", 0.18)
    hinge = sm.JointSpec.revolute("hinge", axis=(0, 0, 1), armature=0.01)
    bend = beam.strain_coordinate(component="kappa_z")
    brace = sm.CoordinateImpedance(
        "brace",
        coordinates=(bend, hinge.coordinate()),
        rest=(0.08, -0.02),
        stiffness=((1.0, -0.5), (-0.5, 0.25)),
        damping=((0.02, 0.01), (0.01, 0.01)),
    )
    spring = sm.CoordinateImpedance(
        "spring",
        coordinates=(bend,),
        rest=(0.03,),
        stiffness=((0.2,),),
        damping=((0.01,),),
    )
    return sm.ModelSpec(beam, root_joint=hinge, passive_elements=(brace, spring)).build(
        spatial_discretization=sm.GVS.legendre(
            order=0, strain_components=("kappa_z",), normalize_rotation=True
        )
    )


def coupled_cells() -> sm.Model:
    """Select two different cells on a floating rod.

    Returns:
        A model with distinct configuration and velocity indices.
    """
    link = uniform_rod("beam", 0.24)
    brace = sm.CoordinateImpedance(
        "brace",
        coordinates=(
            link.strain_coordinate(component="kappa_z", cell=1),
            link.strain_coordinate(component="kappa_z", cell=0),
        ),
        rest=(0.11, -0.07),
        stiffness=((0.5, 0.2), (0.2, 0.3)),
        damping=((0.03, -0.01), (-0.01, 0.02)),
    )
    return sm.ModelSpec(
        link, root_joint=sm.JointSpec.free(), passive_elements=(brace,)
    ).build(
        spatial_discretization=sm.GVS.legendre(
            order=0, cells=2, strain_components=("kappa_z",)
        )
    )


def check_brace_loads(
    run: smx.ModelRuntime, array: Callable, host: Callable, compile_query: Callable
) -> None:
    """Compare hinge and rod loads with a hand assembled two-coordinate spring.

    Args:
        run: One braced rod in double precision.
        array: Import a double precision input.
        host: Copy a query result to NumPy.
        compile_query: Backend transformation for the combined queries.
    """
    params = run.parameters()
    q, v = np.array([0.12, -0.07]), np.array([-0.2, 0.3])
    state = run.state(params, q=array(q[None]), v=array(v[None]))

    @compile_query
    def evaluate(p: Parameters, x: State) -> tuple:
        """Evaluate passive quantities at one common state.

        Args:
            p: Bound physical parameters.
            x: Configuration and rate.

        Returns:
            Matrices, force components, stored energy and acceleration.
        """
        return tuple(
            query(p, x, errors="return")[0]
            for query in (
                run.stiffness_matrix,
                run.damping_matrix,
                run.elastic_force,
                run.damping_force,
                run.passive_force,
                run.elastic_energy,
                run.forward_dynamics,
                run.dynamics_terms,
            )
        )

    k, d, elastic, damping, passive, energy, acceleration, terms = evaluate(
        params, state
    )
    # State order is hinge then bend. The normalized bend contributes EI/L.
    bending = 1e6 * np.pi * 0.01**4 / (4 * 0.18)
    stiffness = np.array([[0.25, -0.5], [-0.5, 1.2 + bending]])
    dissipation = np.array([[0.01, 0.01], [0.01, 0.03]])
    extension = q[1] - 0.08 - 0.5 * (q[0] + 0.02)
    force = np.array(
        [
            -0.5 * extension,
            extension + 0.2 * (q[1] - 0.03) + bending * q[1],
        ]
    )
    stored = 0.5 * (extension**2 + 0.2 * (q[1] - 0.03) ** 2 + bending * q[1] ** 2)
    loss = dissipation @ v
    np.testing.assert_allclose(host(k)[0], stiffness, rtol=1e-10)
    np.testing.assert_allclose(host(d)[0], dissipation, rtol=1e-10)
    np.testing.assert_allclose(host(elastic)[0], force, rtol=1e-10)
    np.testing.assert_allclose(host(damping)[0], loss, rtol=1e-10)
    np.testing.assert_allclose(host(passive)[0], force + loss, rtol=1e-10)
    np.testing.assert_allclose(host(energy)[0], stored, rtol=1e-10)
    required = host(terms.inertia_matrix)[0] @ host(acceleration)[0]
    expected = -(
        host(terms.coriolis_force)[0] + host(terms.gravity_force)[0] + force + loss
    )
    np.testing.assert_allclose(required, expected, rtol=1e-10, atol=1e-11)


def coupled_modes() -> sm.Model:
    """Couple two bending modes in one elimination block.

    Returns:
        A single cell with off-diagonal stiffness and damping.
    """
    link = uniform_rod("beam", 0.25)
    brace = sm.CoordinateImpedance(
        "brace",
        coordinates=tuple(
            link.strain_coordinate(component="kappa_z", mode=i) for i in range(2)
        ),
        rest=(0.08, -0.03),
        stiffness=((1.0, -0.5), (-0.5, 0.5)),
        damping=((0.02, 0.01), (0.01, 0.01)),
    )
    return sm.ModelSpec(link, passive_elements=(brace,)).build(
        spatial_discretization=sm.GVS.legendre(
            order=1, strain_components=("kappa_z",), normalize_rotation=True
        )
    )


def clipped_cells() -> sm.Model:
    """Attach a sensor at a fixed distance along a rod with coupled cells.

    Returns:
        A floating rod whose two strain cells share one elimination block.
    """
    rod = coupled_cells()
    sensor = sm.InertiaSpec(
        "sensor",
        rod.spec.root.frame(s=0.09),
        mass=0.03,
        com=(0.0, 0.0, 0.0),
        inertia_com=sm.diagonal_inertia(1e-5, 2e-5, 2e-5),
    )
    return rod.spec.with_inertias(sensor).build(
        spatial_discretization=rod.link_layouts[0].spatial_discretization
    )


def compound_joint() -> sm.Model:
    """Build an offset hinge and screw with a coupled spring.

    Returns:
        A two axis joint on a single massive body.
    """
    pivot = sm.Transform(xyz=(0.04, -0.01, 0.0), rpy=(0.12, 0.0, 0.0))
    yaw = sm.JointSpec.revolute("yaw", axis=(0, 0, 1), armature=0.001)
    screw = sm.JointSpec.screw(
        "lead", axis=(0, 1, 0), pitch=-0.012, parent_xform=pivot, child_xform=pivot
    )
    joint = sm.JointSpec.compound("mount", motions=(yaw, screw))
    brace = sm.CoordinateImpedance(
        "brace",
        coordinates=(joint.coordinate(motion=screw), joint.coordinate(motion=yaw)),
        rest=(0.1, 0.04),
        stiffness=((0.4, 0.1), (0.1, 0.3)),
        damping=((0.02, 0.0), (0.0, 0.03)),
    )
    body = sm.LinkSpec(
        "payload",
        mass=0.7,
        com=(0.1, 0.02, 0.0),
        inertia_com=sm.diagonal_inertia(0.002, 0.004, 0.005),
    )
    return sm.ModelSpec(body, root_joint=joint, passive_elements=(brace,)).build()


def check_compound_tangent(
    run: smx.ModelRuntime, array: Callable, host: Callable
) -> None:
    """Select a wrist and the final strain column after a quaternion root.

    Args:
        run: Floating compound tree with two bending branches.
        array: Convert host data to a device array.
        host: Copy a device result to NumPy.
    """
    model = run.models[0]
    wrist = model.spec.joints[1]
    yaw = wrist.coordinate(motion=wrist.motions[0])
    bend = model.spec.links[-1].strain_coordinate(component="kappa_z")
    state = run.state(run.parameters())
    values = np.arange(model.num_generalized_velocities, dtype=float)[None, :]
    direction = state.tangent(coordinates="tangent", q=array(values))
    assert state[yaw, bend].q_indices == (8, 11)
    assert direction[yaw, bend].q_indices == (7, 10)
    assert direction[model.spec.root_joint, wrist].q_offsets == (0, 6, 8)
    np.testing.assert_array_equal(host(direction[yaw, bend].q), values[:, [7, 10]])
    updated = direction.at[bend, yaw].set(q=array([[-1, -2]]))
    values[:, [10, 7]] = [-1, -2]
    np.testing.assert_array_equal(host(updated.q), values)


def compound_tree() -> sm.Model:
    """Couple a universal joint to bending on the opposite branch.

    Returns:
        A floating tree with two deformable branches and an offset pivot.
    """
    trunk, left, right = (
        uniform_rod(name, 0.16) for name in ("trunk", "left", "right")
    )
    pivot = sm.Transform(xyz=(0.01, 0, 0))
    yaw = sm.JointSpec.revolute("yaw", axis=(0, 0, 1))
    tilt = sm.JointSpec.revolute(
        "tilt", axis=(0, 1, 0), parent_xform=pivot, child_xform=pivot
    )
    joint = sm.JointSpec.compound("wrist", motions=(yaw, tilt))
    brace = sm.CoordinateImpedance(
        "brace",
        coordinates=(
            joint.coordinate(motion=tilt),
            right.strain_coordinate(component="kappa_z"),
        ),
        rest=(0.04, 0.1),
        stiffness=((0.4, -0.2), (-0.2, 0.3)),
        damping=((0.02, 0.0), (0.0, 0.03)),
    )
    tree = (
        sm.ModelSpec(trunk, root_joint=sm.JointSpec.free())
        .attach(left, parent=trunk.tip, joint=joint)
        .attach(right, parent=trunk.tip, joint=sm.JointSpec.fixed())
    )
    return tree.with_passive_elements(brace).build(
        spatial_discretization=sm.GVS.legendre(
            order=0, strain_components=("kappa_z",), normalize_rotation=True
        )
    )


_IMPLICIT_MECHANISMS = {
    "compound": compound_joint,
    "compound_tree": compound_tree,
    "clipped_cells": clipped_cells,
    "local_modes": coupled_modes,
    "tree": mixed_tree,
    "floating": floating_rod_with_payload,
    "coupling": coupled_joints,
    "branches": coupled_tree,
    "brace": braced_rod,
    "strain_pair": coupled_cells,
}
IMPLICIT_CASES = ("oscillator", "rod", *_IMPLICIT_MECHANISMS)
