"""Constraint equations in JAX."""

from unittest.mock import patch

import diffrax as dfx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import soromox as smx
from soromox import model as sm
from soromox.execution.jax.math.linear_algebra import solve_policy
from soromox.execution.jax.mechanics import recursive
from tests.cases.mechanisms import compliant_arm, rotary_stage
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
from tests.execution.integration_cases import compound_joint, rotor


def test_floating_pin_precision() -> None:
    """Check GPU matrix precision against a double precision saddle point solve."""
    if jax.default_backend() != "gpu":
        pytest.skip("Reduced precision GPU matrix products require CUDA")
    model = floating_pin()
    velocity = np.linspace(-0.3, 0.3, 8 * model.num_generalized_velocities).reshape(
        8, -1
    )
    with jax.enable_x64(True), jax.default_device(jax.devices("gpu")[0]):
        runtime = model.prepare(
            backend="jax", device="cuda:0", num_worlds=8, dtype="float64"
        )
        params = runtime.parameters()
        state = runtime.state(params, v=runtime.import_arrays(velocity))
        rows = runtime.constraint_equations(params, state).values
        jac = np.asarray(rows.jacobian)
        terms = runtime.dynamics_terms(params, state)
        matrix = np.block(
            [
                [np.asarray(terms.inertia_matrix), -jac.swapaxes(1, 2)],
                [jac, np.zeros((8, 3, 3))],
            ]
        )
        load = -np.asarray(
            terms.coriolis_force + terms.gravity_force + terms.passive_force
        )
        rhs = np.c_[load, -np.asarray(rows.acceleration_bias)]
        reference = np.linalg.solve(matrix, rhs[..., None])[:, :-3, 0]
        for solver in ("recursive", "dense"):
            single = model.prepare(
                backend="jax",
                device="cuda:0",
                num_worlds=8,
                dtype="float32",
                forward_dynamics_solver=solver,
            )
            physical = single.parameters()
            trial = single.state(
                physical, v=single.import_arrays(velocity.astype(np.float32))
            )
            evaluate = jax.jit(single.constraint_dynamics, static_argnames=("errors",))
            result, status = evaluate(physical, trial, errors="return")
            status.raise_if_failed()
            error = np.linalg.norm(np.asarray(result.acceleration) - reference)
            assert error < 1e-4 * np.linalg.norm(reference)


def test_constraints() -> None:
    """Check simultaneous rank deficient closure equations."""
    with jax.enable_x64(True), jax.default_device(jax.devices("cpu")[0]):
        for check in (
            check_constraints,
            check_floating_pin,
            check_projection_budget,
            check_projection_momentum,
        ):
            check(
                lambda m: m.prepare(
                    backend="jax", device="cpu", num_worlds=2, dtype="float64"
                ),
                np.asarray,
            )


def test_constrained_steps() -> None:
    """Check fixed step projection in a compiled JAX scan."""
    with jax.enable_x64(True), jax.default_device(jax.devices("cpu")[0]):
        check_constrained_steps(
            lambda m: m.prepare(
                backend="jax", device="cpu", num_worlds=2, dtype="float64"
            ),
            jnp.asarray,
            np.asarray,
        )


@pytest.mark.parametrize("method", [dfx.Tsit5(), dfx.Dopri5(), dfx.Bosh3()])
def test_constrained_diffrax(method: dfx.AbstractSolver) -> None:
    """Preserve a lock, projected sample history and continuous filter state.

    Args:
        method: Adaptive Runge-Kutta solver.
    """
    with jax.enable_x64(True), jax.default_device(jax.devices("cpu")[0]):
        spec = rotor().spec
        locked = spec.with_constraints(
            sm.CoordinateConstraint(
                "lock", spec.root_joint.coordinate(), 0.0, relation="equal"
            )
        )
        runtime = locked.build().prepare(backend="jax", device="cpu", dtype="float64")
        params = runtime.parameters()
        state = runtime.state(params)
        control = runtime.control(motor=jnp.ones((1, 1)))
        solver = runtime.integrator(
            smx.Diffrax(
                solver=method,
                stepsize_controller=dfx.PIDController(rtol=1.0e-7, atol=1.0e-10),
                adjoint=dfx.RecursiveCheckpointAdjoint(),
                max_steps=256,
            ),
            dt=0.001,
            projection_max_iterations=3,
            projection_tolerance=1.0e-9,
        )
        assert solver.projection_max_iterations == 3
        first = solver.rollout(params, state, control, duration=0.003, save_dt=0.001)
        second = solver.resume(
            first.continuation, params, control, duration=0.003, save_dt=0.001
        )
        np.testing.assert_allclose(second.state.q, 0.0, atol=1e-11)
        np.testing.assert_allclose(second.state.v, 0.0, atol=1e-11)
        np.testing.assert_allclose(
            second.continuation.state.actuator_state,
            1 - np.exp(-0.006 / 0.02),
            atol=1.0e-6,
        )


def test_four_bar() -> None:
    """Check a planar closed mechanism with one independent motion."""
    with jax.enable_x64(True), jax.default_device(jax.devices("cpu")[0]):
        check_four_bar(
            lambda m: m.prepare(
                backend="jax", device="cpu", num_worlds=2, dtype="float64"
            ),
            jnp.asarray,
            np.asarray,
        )


def test_adaptive_stop_release() -> None:
    """Check that dense output at the horizon uses the accepted state after reaching the stop."""
    with jax.enable_x64(True), jax.default_device(jax.devices("cpu")[0]):
        tree = rotor().spec
        bound = sm.CoordinateConstraint(
            "stop", tree.root_joint.coordinate(), 0.0, relation="upper"
        )
        runtime = (
            tree.with_constraints(bound)
            .build()
            .prepare(backend="jax", device="cpu", dtype="float64")
        )
        params = runtime.parameters()
        initial = runtime.state(
            params,
            q=jnp.array([[-0.0004]]),
            v=jnp.ones((1, 1)),
            actuator_state=jnp.array([[-2.0]]),
        )
        control = runtime.control(motor=jnp.array([[-2.0]]))
        solver = runtime.integrator(
            smx.Diffrax(
                solver=dfx.Tsit5(),
                stepsize_controller=dfx.PIDController(rtol=1.0e-7, atol=1.0e-10),
                adjoint=dfx.RecursiveCheckpointAdjoint(),
                max_steps=256,
            ),
            dt=0.001,
        )
        result = solver.rollout(params, initial, control, duration=0.001, save_dt=0.001)
        remaining = 0.001 - 0.0008 / (1 + np.sqrt(1 - 0.0016))
        np.testing.assert_allclose(
            result.state.v[:, -1], result.continuation.state.v, atol=1.0e-12
        )
        np.testing.assert_allclose(result.state.v[:, -1], -2 * remaining, atol=1.0e-8)


def test_activation_order_products() -> None:
    """Check derivatives for both orders in which two constraints can activate."""
    with jax.enable_x64(True), jax.default_device(jax.devices("cpu")[0]):
        check_activation_order_products(
            lambda m: m.prepare(
                backend="jax", device="cpu", num_worlds=2, dtype="float64"
            ),
            jnp.asarray,
            np.asarray,
        )


def test_diffrax_successive_activations() -> None:
    """Save samples before, between and after two constraint activations in one accepted step."""
    with jax.enable_x64(True), jax.default_device(jax.devices("cpu")[0]):
        tree = rotary_stage()
        model = tree.with_constraints(
            sm.CoordinateConstraint(
                "base", tree.joints[0].coordinate(), 0.0, relation="lower"
            ),
            sm.CoordinateConstraint(
                "tool", tree.joints[1].coordinate(), 0.0, relation="upper"
            ),
        ).build()
        runtime = model.prepare(backend="jax", device="cpu", dtype="float64")
        params = runtime.parameters()
        initial = runtime.state(
            params, q=jnp.array([[0.0002, -0.0008]]), v=jnp.array([[-1.0, 2.0]])
        )
        solver = runtime.integrator(
            smx.Diffrax(
                solver=dfx.Tsit5(),
                stepsize_controller=dfx.PIDController(rtol=1e-4, atol=1e-3),
                adjoint=dfx.RecursiveCheckpointAdjoint(),
                max_steps=32,
            ),
            dt=0.001,
        )
        result = solver.rollout(
            params, initial, duration=0.001, save_at=[0.0001, 0.0004, 0.0008, 0.001]
        )
        np.testing.assert_array_equal(result.continuation.solver_state.accepted, [1])
        np.testing.assert_allclose(
            result.state.v[0],
            [[-1.0, 2.0], [0.0, 1.0], [1 / 16, 0.0], [1 / 16, 0.0]],
            atol=1e-10,
        )
        np.testing.assert_allclose(
            result.state.q[0, 2:], [[0.0000125, 0.0], [0.000025, 0.0]], atol=1e-10
        )


def test_repeated_activations() -> None:
    """Check repeated constraint activations and their derivatives."""
    with jax.enable_x64(True), jax.default_device(jax.devices("cpu")[0]):
        check_repeated_activations(
            lambda m: m.prepare(
                backend="jax", device="cpu", num_worlds=2, dtype="float64"
            ),
            jnp.asarray,
            np.asarray,
        )


def test_batched_activation_products() -> None:
    """Batch input and output directions through a variable number of activations."""
    with jax.enable_x64(True), jax.default_device(jax.devices("cpu")[0]):
        tree = rotary_stage()
        model = tree.with_constraints(
            sm.CoordinateConstraint(
                "base", tree.joints[0].coordinate(), 0.0, relation="lower"
            ),
            sm.CoordinateConstraint(
                "tool", tree.joints[1].coordinate(), 0.0, relation="upper"
            ),
        ).build()
        runtime = model.prepare(backend="jax", device="cpu", dtype="float64")
        params = runtime.parameters()
        solver = runtime.integrator(smx.SemiImplicitEuler(), dt=0.001)

        def endpoint(q: jax.Array) -> jax.Array:
            """Evaluate both joint angles after the base and tool stop.

            Args:
                q: Initial joint angles.

            Returns:
                Joint angles at the end of the step.
            """
            initial = runtime.state(params, q=q[None], v=jnp.array([[-1.0, 2.0]]))
            end, _ = solver.step(params, initial, errors="return")
            return end.q[0]

        q = jnp.array([0.0002, -0.0008])
        for derivative in (jax.jacfwd, jax.jacrev):
            jacobian = jax.jit(derivative(endpoint))(q)
            np.testing.assert_allclose(jacobian, [[1 / 16, 1 / 16], [0, 0]], atol=1e-10)


def test_closed_projection_derivative() -> None:
    """Remove normal perturbations even if the initial position is consistent."""
    with jax.enable_x64(True), jax.default_device(jax.devices("cpu")[0]):
        tree = compliant_arm()
        lock = sm.CoordinateConstraint(
            "lock", tree.joints[1].coordinate(), 0.0, relation="equal"
        )
        runtime = (
            tree.with_constraints(lock)
            .build()
            .prepare(backend="jax", device="cpu", dtype="float64")
        )
        params = runtime.parameters()

        def project(q: jax.Array) -> jax.Array:
            """Project stored coordinates.

            Args:
                q: Initial coordinates in one world.

            Returns:
                Projected coordinates.
            """
            return runtime.project_state(
                params, runtime.state(params, q=q), errors="return"
            )[0].q

        jac = jax.jacrev(project)(runtime.state(params).q)
        np.testing.assert_allclose(
            np.asarray(jac).reshape(2, 2), np.diag([1.0, 0.0]), atol=1.0e-12
        )


def test_mixed_scale_projection() -> None:
    """Keep a millimetre pin independent of a unit angular constraint in FP32."""
    tree = rotary_stage()
    offset = sm.Transform(xyz=(0.001, 0, 0))
    lock = sm.CoordinateConstraint(
        "hold", tree.joints[1].coordinate(), 0.0, relation="equal"
    )
    model = (
        tree.constrain(
            "pin",
            sm.world_frame.offset(offset),
            tree.root.base.offset(offset),
            kind="point",
        )
        .with_constraints(lock)
        .build()
    )
    run = model.prepare(backend="jax", device="cpu", dtype="float32")
    params = run.parameters()
    guess = run.state(params, q=run.import_arrays(np.array([[0.2, 0.1]], np.float32)))
    projected = run.project_state(params, guess)
    np.testing.assert_allclose(projected.q, 0.0, atol=0.002)


def test_nonlinear_projection_products() -> None:
    """Check the closed and displaced nonlinear solve in forward and reverse mode."""
    tree = compliant_arm()
    anchor = sm.world_frame.offset(sm.Transform(xyz=(0.9, 0.0, 0.0)))
    with jax.enable_x64(True), jax.default_device(jax.devices("cpu")[0]):
        model = tree.constrain("pin", anchor, tree.links[1].tip, kind="point").build()
        runtime = model.prepare(
            backend="jax", device="cpu", dtype="float64", num_worlds=2
        )
        params = runtime.parameters()

        def project(q: jax.Array) -> jax.Array:
            """Project the input positions.

            Args:
                q: Initial angles.

            Returns:
                Angles on the constraint surface.
            """
            state = runtime.state(params, q=q)
            return runtime.project_state(params, state, errors="return")[0].q

        q = jnp.asarray([[0.0, 0.0], [0.2, 0.0]])
        forward, tangent = jax.jvp(project, (q,), (jnp.ones_like(q),))
        reverse, pullback = jax.vjp(project, q)
        np.testing.assert_allclose(jax.jit(project)(q), forward, atol=1.0e-11)
        np.testing.assert_allclose(reverse, forward, atol=1.0e-11)
        np.testing.assert_allclose(tangent, 0.0, atol=1.0e-9)
        np.testing.assert_allclose(pullback(jnp.ones_like(q))[0], 0.0, atol=1.0e-9)


def test_projection_derivatives_are_independent_across_worlds() -> None:
    """A second world requiring more corrections must not change the first derivative."""
    tree = rotor().spec
    anchor = sm.world_frame.offset(sm.Transform(xyz=(1, 0, 0)))
    model = tree.constrain("pin", anchor, tree.root.tip, kind="point").build()
    with jax.enable_x64(True), jax.default_device(jax.devices("cpu")[0]):
        run = model.prepare(backend="jax", device="cpu", dtype="float64", num_worlds=2)
        params = run.parameters()

        @jax.jit
        def project(q: jax.Array) -> jax.Array:
            """Project independent rotors in one compiled batch.

            Args:
                q: One starting angle per world.

            Returns:
                Corrected angles with the original world dimension.
            """
            state = run.state(params, q=q)
            return run.project_state(params, state, tolerance=0.002, errors="return")[
                0
            ].q

        for angles, index in (([0.2, 0.0], 0), ([0.2, 1.0], 0), ([1.0, 0.2], 1)):
            q = jnp.array(angles)[:, None]
            direction = jnp.zeros_like(q).at[index].set(1.0)
            _, tangent = jax.jvp(project, (q,), (direction,))
            _, reverse = jax.vjp(project, q)
            delta = 1e-6 * direction
            expected = (project(q + delta) - project(q - delta)) / 2e-6
            np.testing.assert_allclose(tangent, expected, atol=1e-9)
            np.testing.assert_allclose(reverse(direction)[0], expected, atol=1e-9)


@pytest.mark.parametrize("solver", ["dense", "recursive"])
@pytest.mark.parametrize("solve_additional_loads", [None, False, True])
def test_inertia_response_products(
    solver: str, solve_additional_loads: bool | None
) -> None:
    """Compare mixed products for load columns against an independent dense solve.

    Args:
        solver: Mechanical factorization used to solve the load rows.
        solve_additional_loads: Whether additional responses are needed, or None for unconditional execution.
    """
    with jax.enable_x64(True):
        model = compliant_arm().build()
        runtime = model.prepare(
            backend="jax", dtype="float64", num_worlds=2, forward_dynamics_solver=solver
        )
        params = runtime.parameters()
        q = jnp.array([[0.2, 0.4], [0.8, -0.3]])
        loads = jnp.arange(12, dtype=q.dtype).reshape(2, 3, 2) / 5

        def reference(q: jax.Array, loads: jax.Array) -> jax.Array:
            """Solve the reference systems.

            Args:
                q: World configurations.
                loads: Independent applied effort rows.

            Returns:
                Free accelerations and two response columns.
            """
            state = runtime.state(params, q=q)
            terms = runtime.dynamics_terms(params, state, errors="return")[0]
            rhs = loads.at[:, 0].add(
                -terms.gravity_force - terms.coriolis_force - terms.passive_force
            )
            if solve_additional_loads is False:
                rhs = rhs.at[:, 1:].set(0.0)
            return jnp.linalg.solve(terms.inertia_matrix, rhs.swapaxes(1, 2))

        def evaluate(q: jax.Array, loads: jax.Array) -> jax.Array:
            """Compute the first effort and the additional responses together.

            Args:
                q: World configurations.
                loads: Primary effort followed by extra load rows.

            Returns:
                Solution columns in velocity order.
            """
            state = runtime.state(params, q=q)
            return runtime.query("forward_dynamics").evaluate(
                params,
                state,
                generalized_input=loads,
                solve_additional_loads=None
                if solve_additional_loads is None
                else jnp.asarray(solve_additional_loads),
            )[0]

        direction = (q * 0.5, jnp.cos(loads))
        seed = jnp.sin(loads.swapaxes(1, 2))
        expected = jax.jvp(reference, (q, loads), direction)
        adjoints = jax.vjp(reference, q, loads)[1](seed)
        token = solve_policy.set("mixed")
        try:
            actual = jax.jvp(evaluate, (q, loads), direction)
            gradients = jax.vjp(evaluate, q, loads)[1](seed)
        finally:
            solve_policy.reset(token)
        for value, target in zip(
            (*actual, *gradients), (*expected, *adjoints), strict=True
        ):
            np.testing.assert_allclose(value, target, rtol=1e-10, atol=1e-11)


@pytest.mark.parametrize("solver", ["dense", "recursive"])
def test_projected_inertia_products(solver: str) -> None:
    """Compare accepted inertia reuse and its derivatives against fresh steps.

    Args:
        solver: Mechanical factorization for projection and implicit stages.
    """
    with jax.enable_x64(True), jax.default_device(jax.devices("cpu")[0]):
        spec = compliant_arm()
        lock = sm.CoordinateConstraint(
            "lock", spec.joints[0].coordinate(), 0.1, relation="equal"
        )
        runtime = (
            spec.with_constraints(lock)
            .build()
            .prepare(
                backend="jax",
                device="cpu",
                num_worlds=2,
                dtype="float64",
                forward_dynamics_solver=solver,
            )
        )
        method = runtime.integrator(smx.LinearlyImplicitEuler(), dt=0.002)
        params = runtime.parameters()
        q = jnp.array([[0.1, 0.3], [0.1, -0.7]])
        v = jnp.array([[0.2, 0.5], [0.4, -0.8]])

        def endpoint(configuration: jax.Array, *, reuse: bool) -> jax.Array:
            """Advance two steps with or without carrying physical data.

            Args:
                configuration: Initial joint coordinates.
                reuse: Use the compiled rollout.

            Returns:
                Final velocities of both worlds.
            """
            state = runtime.state(params, q=configuration, v=v)
            if reuse:
                result, _ = method.rollout(
                    params, state, duration=0.004, errors="return"
                )
                state = result.continuation.state
            else:
                for _ in range(2):
                    state, _ = method.step(params, state, errors="return")
            return state.v

        def products(reuse: bool) -> tuple[jax.Array, jax.Array, jax.Array]:
            """Evaluate the endpoint and both differential products.

            Args:
                reuse: Carry physical data between accepted steps.

            Returns:
                Endpoint, directional derivative and adjoint product.
            """
            fn = jax.jit(lambda x: endpoint(x, reuse=reuse))
            value, tangent = jax.jvp(fn, (q,), (v,))
            return value, tangent, jax.vjp(fn, q)[1](v)[0]

        for actual, expected in zip(products(True), products(False), strict=True):
            np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("solver", ["dense", "recursive"])
def test_projected_impedance(solver: str) -> None:
    """Compare projected rollouts and fresh implicit steps after armature edits.

    Args:
        solver: Mechanical factorization for the rollout.
    """
    with jax.enable_x64(True), jax.default_device(jax.devices("cpu")[0]):
        check_projected_impedance(
            lambda model: model.prepare(
                backend="jax",
                device="cpu",
                num_worlds=2,
                dtype="float64",
                forward_dynamics_solver=solver,
            ),
            np.asarray,
        )


@pytest.mark.parametrize("solver", ["dense", "recursive"])
def test_floating_pin_rollout_products(solver: str) -> None:
    """Compare length and velocity sensitivities across a projected endpoint.

    Args:
        solver: Factorization used in both projection and the implicit step.
    """
    with jax.enable_x64(True), jax.default_device(jax.devices("cpu")[0]):
        model = floating_pin()
        runtime = model.prepare(
            backend="jax",
            device="cpu",
            num_worlds=1,
            dtype="float64",
            forward_dynamics_solver=solver,
        )
        method = runtime.integrator(smx.LinearlyImplicitEuler(), dt=1e-4)
        params = runtime.parameters()
        rod = model.spec.root
        length = jnp.array([0.201])
        velocity = jnp.linspace(-0.2, 0.3, model.num_generalized_velocities)[None, :]

        def endpoint(
            length: jax.Array, velocity: jax.Array, *, reuse: bool
        ) -> jax.Array:
            """Advance a moving rod whose initial tip needs projection.

            Args:
                length: Rod length in metres.
                velocity: Initial generalized velocities.
                reuse: Share physical inertia across steps in a rollout.

            Returns:
                Terminal configuration and velocity.
            """
            fields = params.at[rod].set(length=length)
            state = runtime.state(fields, v=velocity)
            if reuse:
                result, _ = method.rollout(
                    fields, state, duration=2e-4, errors="return"
                )
                state = result.continuation.state
            else:
                state = jax.lax.fori_loop(
                    0, 2, lambda _, x: method.step(fields, x, errors="return")[0], state
                )
            return jnp.concatenate((state.q, state.v), axis=1)

        def products(reuse: bool) -> tuple[jax.Array, ...]:
            """Differentiate the endpoint with respect to both inputs.

            Args:
                reuse: Evaluate the rollout or fresh steps.

            Returns:
                Endpoint, directional derivative and gradients of an endpoint loss.
            """
            fn = jax.jit(lambda size, v: endpoint(size, v, reuse=reuse))
            value, push = jax.linearize(fn, length, velocity)
            direction = (jnp.array([0.01]), jnp.flip(velocity, axis=1))
            adjoint = jax.linear_transpose(push, length, velocity)(jnp.ones_like(value))
            return value, push(*direction), *adjoint

        for actual, expected in zip(products(True), products(False), strict=True):
            assert jnp.all(jnp.isfinite(actual))
            np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-9)


@pytest.mark.parametrize("coupled", [False, True])
@pytest.mark.parametrize(
    "method", [smx.LinearlyImplicitEuler(), smx.SemiImplicitEuler()]
)
def test_projected_compound_motion(
    coupled: bool, method: smx.IntegrationMethod
) -> None:
    """Verify recursive column reuse across projection and the next stage.

    Args:
        coupled: Couple the hinge and screw with a passive spring.
        method: Euler scheme consuming the projected configuration.
    """
    spec = compound_joint().spec
    if not coupled:
        spec = spec.with_passive_elements()
    joint = spec.joints[0]
    lock = sm.CoordinateConstraint(
        "lock", joint.coordinate(motion=joint.motions[0]), 0.1, relation="equal"
    )
    with jax.enable_x64(True):
        runtime = (
            spec.with_constraints(lock)
            .build()
            .prepare(
                backend="jax",
                num_worlds=2,
                dtype="float64",
                forward_dynamics_solver="recursive",
            )
        )
        params = runtime.parameters()
        initial = runtime.state(
            params,
            q=jnp.array([[0.1, 0.3], [0.1, -0.7]]),
            v=jnp.array([[0.2, 0.5], [0.4, -0.8]]),
        )
        solver = runtime.integrator(method, dt=0.002)
        with patch.object(
            recursive, "eval_motion", wraps=recursive.eval_motion
        ) as motion:
            result = solver.rollout(params, initial, duration=0.006)
        dynamics = [
            call for call in motion.call_args_list if call.kwargs["compute_bias"]
        ]
        assert dynamics and all(
            call.kwargs["retained_columns"] is not None for call in dynamics
        )
        expected = jax.lax.fori_loop(
            0, 3, lambda _, x: solver.step(params, x, errors="return")[0], initial
        )
        actual = result.continuation.state
        np.testing.assert_allclose(actual.q, expected.q, atol=1e-11, rtol=1e-10)
        np.testing.assert_allclose(actual.v, expected.v, atol=1e-11, rtol=1e-10)


def test_transmission_bias() -> None:
    """Check moving chord and helical rows with opposite constraint signs."""
    with jax.enable_x64(True):
        device = "cuda:0" if jax.default_backend() == "gpu" else "cpu"
        check_transmission_bias("jax", device, np.asarray)


@pytest.mark.parametrize("roll", [0.0, 0.45])
def test_weld_convective_acceleration(roll: float) -> None:
    """Check the weld Jacobian and bias against the differentiated position gap.

    Args:
        roll: Fixed offset breaking alignment with the hinge axis.
    """
    with jax.enable_x64(True):
        tree = compliant_arm()
        tip = tree.links[1].tip.offset(sm.Transform(rpy=(roll, 0.0, 0.0)))
        model = tree.constrain("bridge", tree.links[0].tip, tip, kind="weld").build()
        run = model.prepare(backend="jax", dtype="float64")
        params = run.parameters()
        q = jnp.asarray([[0.3, -0.4]])
        v = jnp.asarray([[0.7, 0.6]])

        def gap(position: jax.Array) -> jax.Array:
            """Evaluate the six configuration residuals.

            Args:
                position: Hinge positions.

            Returns:
                Translation and rotation errors.
            """
            state = run.state(params, q=position, v=v)
            return run.constraint_equations(params, state).values.position_error

        block = run.constraint_equations(params, run.state(params, q=q, v=v)).values
        jacobian, change = jax.jvp(jax.jacfwd(gap), (q,), (v,))
        np.testing.assert_allclose(block.jacobian, jacobian[:, :, 0, :], atol=1e-12)
        expected = change[:, :, 0, :] @ v[0]
        np.testing.assert_allclose(
            block.acceleration_bias, expected, rtol=1e-11, atol=1e-12
        )
        if roll:
            assert jnp.linalg.norm(expected[:, 3:]) > 1e-4
