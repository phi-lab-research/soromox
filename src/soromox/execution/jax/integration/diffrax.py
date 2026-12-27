"""Diffrax integration for JAX worlds with independent adaptive histories."""

from typing import NamedTuple

import diffrax as dfx
import jax
import jax.numpy as jnp
import numpy as np

from ...arrays import Control, Parameters, State
from ...integration import Continuation, Rollout
from ...queries import UnsupportedQueryError
from ...status import StatusCode
from ..status import make_status


class History(NamedTuple):
    """Per-world Diffrax restart data and counters for this interval."""

    solver_state: object
    controller_state: object
    made_jump: object
    next_dt: object
    accepted: object
    rejected: object


class _Controller(dfx.AbstractStepSizeController):
    """Preserve the proposed step before Diffrax clips it to the final time."""

    inner: dfx.AbstractStepSizeController

    def wrap(self, direction):
        return _Controller(self.inner.wrap(direction))

    def init(self, terms, t0, t1, y0, dt0, args, func, error_order):
        next_time, state = self.inner.init(
            terms, t0, t1, y0, dt0, args, func, error_order
        )
        return next_time, (state, next_time - t0)

    def adapt_step_size(
        self, t0, t1, y0, y1_candidate, args, y_error, error_order, controller_state
    ):
        keep, start, end, jump, state, result = self.inner.adapt_step_size(
            t0, t1, y0, y1_candidate, args, y_error, error_order, controller_state[0]
        )
        return keep, start, end, jump, (state, end - start), result


def offsets(duration, save_dt, save_at):
    """Resolve dense observations separately from the accepted endpoint.

    Args:
        duration: Elapsed seconds.
        save_dt: Optional regular period.
        save_at: Optional exact offsets.

    Returns:
        Strictly increasing offsets in seconds.
    """
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("Expected positive finite duration")
    if save_dt is not None:
        if save_at is not None or not np.isfinite(save_dt) or save_dt <= 0:
            raise ValueError("Supply one positive save_dt or explicit save_at")
        times = np.arange(0, duration, save_dt)
        return np.r_[times[times < duration * (1 - 1e-14)], duration]
    times = np.asarray([duration] if save_at is None else save_at)
    if (
        times.ndim != 1
        or not times.size
        or not np.isfinite(times).all()
        or min(times) < 0
        or max(times) > duration
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("save_at must increase within the duration")
    return times


class Adaptive:
    """Independent adaptive integration of each homogeneous JAX world."""

    def __init__(self, runtime, method, dt):
        if (
            not np.isfinite(dt)
            or dt <= 0
            or not isinstance(method.max_steps, int)
            or method.max_steps < 1
        ):
            raise ValueError("Expected positive dt and a bounded step budget")
        if not isinstance(
            method.adjoint,
            (dfx.RecursiveCheckpointAdjoint, dfx.ForwardMode, dfx.DirectAdjoint),
        ):
            raise UnsupportedQueryError("Unsupported Diffrax adjoint")
        if not isinstance(
            method.solver, (dfx.Tsit5, dfx.Dopri5, dfx.Bosh3)
        ) or not isinstance(method.stepsize_controller, dfx.PIDController):
            raise UnsupportedQueryError(
                "Diffrax restart requires a supported explicit Runge-Kutta solver and PIDController"
            )
        self.runtime = runtime
        self.method = method
        self.dt = dt
        self.single = runtime.models[0].prepare(
            backend="jax",
            device="cpu"
            if runtime.device.platform == "cpu"
            else f"cuda:{runtime.device.id}",
            num_worlds=1,
            dtype=runtime.dtype,
        )
        self.single.query("state_derivative")

    def step(self, *args, **kwargs):
        """Reject an adaptive step without a requested horizon."""
        raise UnsupportedQueryError("Use rollout or resume for Diffrax")

    def rollout(
        self,
        params,
        state,
        control=None,
        *,
        duration,
        save_dt=None,
        save_at=None,
        errors="raise",
    ):
        """Solve one smooth interval.

        Args:
            params: Physical parameters.
            state: Initial state.
            control: Constant input.
            duration: Elapsed time.
            save_dt: Regular sampling period.
            save_at: Explicit dense observation offsets.
            errors: Host check or returned status.

        Returns:
            Saved samples, endpoint and restart data.
        """
        return self._run(
            params, state, control, duration, save_dt, save_at, errors, None
        )

    def resume(
        self,
        continuation,
        params,
        control=None,
        *,
        duration,
        save_dt=None,
        save_at=None,
        errors="raise",
    ):
        """Resume a smooth interval at the previous endpoint.

        Args:
            continuation: Checkpoint from this solver.
            params: Same physical parameters.
            control: Same constant input.
            duration: Additional elapsed seconds.
            save_dt: Regular sampling period.
            save_at: Offsets from this checkpoint.
            errors: Host check or returned status.

        Returns:
            Additional samples and updated restart state.
        """
        if continuation.signature is not self or not isinstance(
            continuation.solver_state, History
        ):
            raise ValueError("Missing or incompatible Diffrax history")
        return self._run(
            params,
            continuation.state,
            control,
            duration,
            save_dt,
            save_at,
            errors,
            continuation,
        )

    def _run(
        self, params, state, control, duration, save_dt, save_at, errors, checkpoint
    ):
        run, method = self.runtime, self.method
        if errors not in ("raise", "return"):
            raise ValueError("Choose errors='raise' or errors='return'")
        if control is None:
            control = run.control()
        if any(x.runtime is not run for x in (params, state, control)):
            raise ValueError("Operands must belong to this runtime")
        ts = jnp.asarray(offsets(duration, save_dt, save_at), dtype=run.dtype)
        model = run.models[0]

        def make_state(runtime, t, y):
            return State(
                runtime,
                {
                    (model, None, k): a
                    for k, a in zip(
                        ("time", "q", "v", "actuator_state"),
                        (t[..., None], *y),
                        strict=True,
                    )
                },
            )

        def field(t, y, args):
            p, u = args
            x = make_state(self.single, t[None], jax.tree.map(lambda a: a[None], y))
            rate, status = self.single.state_derivative(p, x, u, errors="return")
            return tuple(jnp.where(status.code[0] == 0, a[0], jnp.nan) for a in rate)

        def solve(i):
            def select(data, cls):
                return cls(
                    self.single,
                    {k: v[i % v.shape[0]][None] for k, v in data._leaves.items()},
                )

            t0 = state.time[i, 0]
            y0 = state.q[i], state.v[i], state.actuator_state[i]
            dt = jnp.asarray(self.dt, dtype=run.dtype)
            restart = {}
            if checkpoint is not None:
                old = jax.tree.map(lambda x: x[i], checkpoint.solver_state)
                dt = old.next_dt
                restart = {
                    "solver_state": old.solver_state,
                    "controller_state": (old.controller_state, dt),
                    "made_jump": old.made_jump,
                }
            sol = dfx.diffeqsolve(
                dfx.ODETerm(field),
                method.solver,
                t0=t0,
                t1=t0 + duration,
                dt0=dt,
                y0=y0,
                args=(select(params, Parameters), select(control, Control)),
                stepsize_controller=_Controller(method.stepsize_controller),
                saveat=dfx.SaveAt(
                    ts=t0 + ts,
                    t1=True,
                    solver_state=True,
                    controller_state=True,
                    made_jump=True,
                ),
                max_steps=method.max_steps,
                adjoint=method.adjoint,
                throw=False,
                **restart,
            )
            controller, next_dt = sol.controller_state
            history = History(
                sol.solver_state,
                controller,
                sol.made_jump,
                next_dt,
                sol.stats["num_accepted_steps"],
                sol.stats["num_rejected_steps"],
            )
            code = jnp.where(
                sol.result == dfx.RESULTS.successful,
                0,
                jnp.where(
                    sol.result == dfx.RESULTS.max_steps_reached,
                    int(StatusCode.STEP_LIMIT),
                    int(StatusCode.NO_CONVERGENCE),
                ),
            )
            if checkpoint is not None:
                code = jnp.where(
                    checkpoint.valid[i], code, int(StatusCode.INVALID_INPUT)
                )
            return sol.ts, sol.ys, history, code

        times, values, hist, codes = jax.vmap(solve)(jnp.arange(run.num_worlds))
        status = make_status(codes, 12)
        values = jax.tree.map(
            lambda y: jnp.where(codes[:, None, None] == 0, y, jnp.nan), values
        )
        saved = make_state(
            run, times[:, : len(ts)], tuple(x[:, : len(ts)] for x in values)
        )
        end = make_state(run, times[:, -1], tuple(x[:, -1] for x in values))
        result = Rollout(
            times[:, : len(ts)], saved, Continuation(self, end, codes == 0, hist)
        )
        if errors == "return":
            return result, status
        status.raise_if_failed()
        return result
