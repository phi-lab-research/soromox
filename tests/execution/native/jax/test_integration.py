"""JAX integration tests."""

from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import soromox as smx
from tests.execution.integration_cases import (
    IMPLICIT_CASES,
    check_custom_method,
    check_linearly_implicit_euler,
    check_steps,
    midpoint,
    rotor,
)


@pytest.mark.parametrize("solver", ["dense", "recursive"])
def test_fixed_steps(solver: str) -> None:
    """Check the CPU scan and rollback.

    Args:
        solver: Forward method used at each integration stage.
    """
    with jax.enable_x64(True), jax.default_device(jax.devices("cpu")[0]):
        run = rotor().prepare(
            backend="jax",
            device="cpu",
            num_worlds=2,
            dtype="float64",
            forward_dynamics_solver=solver,
        )
        check_steps(run, jnp.asarray, np.asarray)


@pytest.mark.parametrize("method", [smx.SemiImplicitEuler(), midpoint()])
def test_repeated_rollout_trace(method: smx.IntegrationMethod) -> None:
    """Reuse the compiled scan while changing commands and differentiating.

    Args:
        method: Built-in or user supplied integration method.
    """
    with jax.enable_x64(True), jax.default_device(jax.devices("cpu")[0]):
        runtime = rotor().prepare(backend="jax", device="cpu", dtype="float64")
        solver = runtime.integrator(method, dt=0.001)
        params = runtime.parameters()
        state = runtime.state(params)

        def velocity(command: jax.Array) -> jax.Array:
            """Read the terminal velocity of the filtered rotor.

            Args:
                command: Scalar motor command.

            Returns:
                Velocity after three steps.
            """
            control = runtime.control(motor=command.reshape(1, 1))
            result, _ = solver.rollout(
                params, state, control, duration=0.003, errors="return"
            )
            return result.continuation.state.v[0, 0]

        with patch.object(
            type(solver), "_advance", autospec=True, side_effect=type(solver)._advance
        ) as traced:
            first = velocity(jnp.array(1.0))
            before = traced.call_count
            second = velocity(jnp.array(2.0))
            assert before > 0 and traced.call_count == before
        np.testing.assert_allclose(second, 2 * first)
        np.testing.assert_allclose(jax.jit(jax.grad(velocity))(jnp.array(1.0)), first)


def test_custom_method() -> None:
    """Advance with a user supplied method through the JAX scan."""
    with jax.enable_x64(True), jax.default_device(jax.devices("cpu")[0]):
        run = rotor().prepare(
            backend="jax", device="cpu", num_worlds=2, dtype="float64"
        )
        check_custom_method(run, jnp.asarray, np.asarray)


@pytest.mark.parametrize("solver", ["dense", "recursive"])
@pytest.mark.parametrize("case", IMPLICIT_CASES)
def test_linearly_implicit_euler(solver: str, case: str) -> None:
    """Check passive integration, retraction, and step sensitivities.

    Args:
        solver: Factorization used for the effective inertia.
        case: Mechanism or analytical reference to check.
    """
    with jax.enable_x64(True), jax.default_device(jax.devices("cpu")[0]):
        check_linearly_implicit_euler("jax", "cpu", solver, case, np.asarray, jax.jit)
    # Reduced precision GPU products can corrupt small pivots on the branches.
    if (
        case
        in (
            "branches",
            "brace",
            "local_modes",
            "clipped_cells",
            "compound",
            "compound_tree",
        )
        and jax.default_backend() == "gpu"
    ):
        with jax.enable_x64(True), jax.default_device(jax.devices("gpu")[0]):
            check_linearly_implicit_euler(
                "jax", "cuda:0", solver, case, np.asarray, jax.jit
            )


def test_endpoint_history() -> None:
    """Compare the default sample with a trajectory, including a failed world."""
    run = rotor().prepare(backend="jax", device="cpu", num_worlds=2)
    solver = run.integrator(smx.SemiImplicitEuler(), dt=0.001)
    params = run.parameters()
    state = run.state(params)
    control = run.control(
        motor=run.import_arrays(np.array([[1.0], [np.nan]], dtype=np.float32))
    )
    result, status = solver.rollout(
        params, state, control, duration=0.003, errors="return"
    )
    history, diagnostics = solver.rollout(
        params, state, control, duration=0.003, save_dt=0.001, errors="return"
    )
    np.testing.assert_array_equal(result.continuation.valid, [True, False])
    for actual, expected in zip(
        jax.tree.leaves(status), jax.tree.leaves(diagnostics), strict=True
    ):
        np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(result.times, history.times[:, -1:])
    for actual, expected, last in zip(
        jax.tree.leaves(result.state),
        jax.tree.leaves(history.state),
        jax.tree.leaves(result.continuation.state),
        strict=True,
    ):
        np.testing.assert_array_equal(actual, expected[:, -1:])
        np.testing.assert_array_equal(actual[:, 0], last)


@pytest.mark.parametrize("save_at", [(0.0,), (0.003,), (0.0, 0.003)])
def test_compiled_boundaries(save_at: tuple[float, ...]) -> None:
    """Check saved boundaries and command gradients against a full trajectory.

    Args:
        save_at: Initial time, terminal time or both.
    """
    run = rotor().prepare(backend="jax", device="cpu", num_worlds=2)
    solver = run.integrator(smx.SemiImplicitEuler(), dt=0.001)
    params = run.parameters()
    initial = run.state(params)

    def evaluate(command: jax.Array, *, full: bool) -> tuple[jax.Array, jax.Array]:
        """Consume the requested states and the continuation inside JIT.

        Args:
            command: Held motor commands.
            full: Gather the same samples from all accepted steps.

        Returns:
            Scalar loss and diagnostic codes for each world.
        """
        result, status = solver.rollout(
            params,
            initial,
            run.control(motor=command),
            duration=0.003,
            save_at=None if full else save_at,
            save_dt=0.001 if full else None,
            errors="return",
        )
        history = result.state.v
        if full:
            history = history[:, jnp.asarray([round(t / 0.001) for t in save_at])]
        return jnp.sum(history) + jnp.sum(result.continuation.state.v), status.code

    command = jnp.array([[1.0], [2.0]], dtype=initial.v.dtype)
    consume = jax.jit(
        jax.value_and_grad(evaluate, has_aux=True), static_argnames="full"
    )
    (result, codes), gradient = consume(command, full=False)
    (reference, expected_codes), expected_gradient = consume(command, full=True)
    np.testing.assert_array_equal(codes, expected_codes)
    np.testing.assert_allclose(result, reference)
    np.testing.assert_allclose(gradient, expected_gradient)
