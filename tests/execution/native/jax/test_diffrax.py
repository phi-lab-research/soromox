"""Adaptive save grids, restart and reverse products."""

import diffrax as dfx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import soromox as smx
from soromox.execution.integration import Rollout
from soromox.execution.jax.integration.diffrax import (
    DiffraxIntegrator,
    DiffraxRestartState,
)
from soromox.execution.status import Status
from tests.execution.integration_cases import check_rollout, rotor


def test_adaptive_restart() -> None:
    """Recover the exact filter law through two intervals and an unsaved boundary."""
    with jax.enable_x64(True), jax.default_device(jax.devices("cpu")[0]):
        run = rotor().prepare(
            backend="jax", device="cpu", dtype="float64", num_worlds=2
        )
        p = run.parameters()
        x = run.state(p)
        method = smx.Diffrax(
            solver=dfx.Tsit5(),
            stepsize_controller=dfx.PIDController(rtol=1e-9, atol=1e-11),
            adjoint=dfx.RecursiveCheckpointAdjoint(),
            max_steps=256,
        )
        solver = run.integrator(method, dt=0.0001)
        with pytest.raises(smx.UnsupportedQueryError):
            solver.step(p, x)

        assert isinstance(solver, DiffraxIntegrator)

        def loss(
            u: jax.Array,
        ) -> tuple[jax.Array, tuple[Rollout, Rollout, Status, Status]]:
            """Differentiate a resumed solve with respect to a held command.

            Args:
                u: Motor commands with one row per world.

            Returns:
                Summed terminal filter values and both rollouts and statuses.
            """
            control = run.control(motor=u)
            first, status = solver.rollout(
                p, x, control, duration=0.015, save_at=[0.01], errors="return"
            )
            last, second = solver.resume(
                first.continuation, p, control, duration=0.015, errors="return"
            )
            return last.state.actuator_state.sum(), (first, last, status, second)

        u = jnp.array([[1.0], [2.0]])
        (value, (first, last, status, second)), gradient = jax.jit(
            jax.value_and_grad(loss, has_aux=True)
        )(u)
        status.raise_if_failed()
        second.raise_if_failed()
        check_rollout(first, np.asarray, sample_time=0.01, end_time=0.015)
        check_rollout(last, np.asarray, sample_time=0.03, end_time=0.03)
        assert isinstance(last.continuation.solver_state, DiffraxRestartState)
        expected = 1 - np.exp(-1.5)
        np.testing.assert_allclose(gradient, expected, atol=1e-8)
        np.testing.assert_allclose(value, 3 * expected, atol=1e-8)
        np.testing.assert_allclose(
            first.state.actuator_state[:, 0], u * (1 - np.exp(-0.5))
        )
        np.testing.assert_allclose(
            first.continuation.state.actuator_state, u * (1 - np.exp(-0.75))
        )
        history = first.continuation.solver_state
        assert np.all(history.next_dt > solver.dt)
        other = solver.rollout(
            p, x, run.control(motor=u), duration=0.015, save_dt=0.001
        )
        for name in ("accepted", "rejected"):
            np.testing.assert_array_equal(
                getattr(history, name), getattr(other.continuation.solver_state, name)
            )


def test_failure_is_local() -> None:
    """Limit the step budget so only the moving world needs a retry."""
    with jax.enable_x64(True), jax.default_device(jax.devices("cpu")[0]):
        run = rotor().prepare(
            backend="jax", device="cpu", dtype="float64", num_worlds=2
        )
        p = run.parameters()
        x = run.state(p)
        method = smx.Diffrax(
            solver=dfx.Tsit5(),
            stepsize_controller=dfx.PIDController(rtol=1e-10, atol=1e-12),
            adjoint=dfx.RecursiveCheckpointAdjoint(),
            max_steps=1,
        )
        solver = run.integrator(method, dt=0.02)
        h, status = solver.rollout(
            p,
            x,
            run.control(motor=jnp.array([[0.0], [2.0]])),
            duration=0.02,
            errors="return",
        )
        np.testing.assert_array_equal(h.continuation.valid, [True, False])
        assert int(status.code[1]) != 0
        assert h.continuation.solver_state.rejected[1] == 1
        assert jnp.isnan(h.state.q[1]).all()
