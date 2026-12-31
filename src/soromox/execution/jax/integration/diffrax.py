"""Diffrax integration for JAX worlds with independent adaptive histories."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, NamedTuple, Never, TypeVar

import diffrax as dfx
import jax
import jax.numpy as jnp
import numpy as np

from ...arrays import Control, Parameters, State
from ...integration import Continuation, Diffrax, Rollout
from ...integration.projection import ConstrainedIntegrator
from ...queries import ErrorPolicy, UnsupportedQueryError
from ...status import OPERATION_IDS, Status, StatusCode
from ..devices import primary_device
from ..status import make_status

if TYPE_CHECKING:
    from ...runtime import ModelRuntime

_State = tuple[jax.Array, jax.Array, jax.Array]
_Operands = TypeVar("_Operands", Parameters, Control)
_Time = float | jax.Array


class DiffraxRestartState(NamedTuple):
    """Per-world Diffrax restart data and counters for this interval."""

    solver_state: Any
    """Solver cache at the accepted endpoint."""
    controller_state: Any
    """Adaptive controller history needed for the next interval."""
    made_jump: jax.Array
    """Flag indicating a discontinuity at the endpoint."""
    next_dt: jax.Array
    """Proposed next step in seconds before clipping to the horizon."""
    accepted: jax.Array
    """Number of accepted steps in this interval."""
    rejected: jax.Array
    """Number of rejected trials in this interval."""


class _StepSizeRecorder(dfx.AbstractStepSizeController):
    """Preserve the proposed step before Diffrax clips it to the final time."""

    inner: dfx.AbstractStepSizeController
    """Controller that decides whether to accept each trial."""

    def wrap(self, direction: int | jax.Array) -> _StepSizeRecorder:
        """Configure the wrapped controller for the integration direction.

        Args:
            direction: Positive one for forward time or negative one for reverse time.

        Returns:
            Recorder containing the direction specific controller.
        """
        return _StepSizeRecorder(self.inner.wrap(direction))

    def init(
        self,
        terms: dfx.AbstractTerm,
        t0: _Time,
        t1: _Time,
        y0: _State,
        dt0: _Time | None,
        args: tuple[Parameters, Control],
        func: Callable,
        error_order: _Time | None,
    ) -> tuple[_Time, tuple[Any, _Time]]:
        """Capture the first proposal from the Diffrax controller.

        Args:
            terms: Differential equation for one world.
            t0: Initial time in seconds.
            t1: End of the requested interval in seconds.
            y0: Initial configuration, velocity and actuator state.
            dt0: Initial step in seconds or None for automatic selection.
            args: Parameters and command held over the interval.
            func: Vector field evaluator supplied by the solver.
            error_order: Order of the error estimate, if known.

        Returns:
            First trial endpoint and a pair of controller state and trial duration.
        """
        next_time, state = self.inner.init(
            terms, t0, t1, y0, dt0, args, func, error_order
        )
        return next_time, (state, next_time - t0)

    def adapt_step_size(
        self,
        t0: _Time,
        t1: _Time,
        y0: _State,
        y1_candidate: _State,
        args: tuple[Parameters, Control],
        y_error: _State | None,
        error_order: _Time | None,
        controller_state: tuple[Any, _Time],
    ) -> tuple[
        bool | jax.Array, _Time, _Time, bool | jax.Array, tuple[Any, _Time], dfx.RESULTS
    ]:
        """Retain the next proposed duration on accepted and rejected trials.

        Args:
            t0: Trial start in seconds.
            t1: Trial end in seconds.
            y0: State at the trial start.
            y1_candidate: Proposed endpoint state.
            args: Physical parameters and held control.
            y_error: Local error estimate for each state field, when available.
            error_order: Order of the error estimate, if known.
            controller_state: Controller history and last proposed duration.

        Returns:
            Acceptance flag, next start and end times, jump flag, updated
            history paired with the proposed duration, and Diffrax result code.
        """
        keep, start, end, jump, state, result = self.inner.adapt_step_size(
            t0, t1, y0, y1_candidate, args, y_error, error_order, controller_state[0]
        )
        return keep, start, end, jump, (state, end - start), result


def offsets(
    duration: float, save_dt: float | None, save_at: Sequence[float] | None
) -> np.ndarray:
    """Resolve dense observations separately from the accepted endpoint.

    Args:
        duration: Elapsed seconds.
        save_dt: Optional regular period.
        save_at: Optional exact offsets.

    Returns:
        Strictly increasing offsets in seconds. With no schedule, save
        just the endpoint. A regular grid includes both endpoints.

    Raises:
        ValueError: If the duration or grid is invalid or both schedules are set.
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


class _ProjectedSample(NamedTuple):
    """Reconstruct a saved sample from its accepted interval start.

    Args:
        interpolate: Wrapped solver's local interpolation function.
        project: Project the proposed state and resolve constraint activations.
        operands: Physical parameters and held commands.
        start: Time of the accepted interval start.
        initial_state: Consistent state at that time.
    """

    interpolate: Callable
    project: Callable
    operands: tuple
    start: _Time
    initial_state: _State

    def evaluate(self, time: _Time) -> _State:
        """Account for constraints that activate before the requested time.

        Args:
            time: Sample time within the interval.

        Returns:
            Projected sample including motion after each impulse.
        """
        return self.project(
            time, self.interpolate(time), self.operands, self.start, self.initial_state
        )


class _ProjectedSolver(dfx.AbstractWrappedSolver):
    """Project trial endpoints before Diffrax decides whether to accept them."""

    solver: dfx.AbstractSolver
    project: Callable

    @property
    def term_structure(self) -> Any:
        """Describe the wrapped vector field.

        Returns:
            Native term structure.
        """
        return self.solver.term_structure

    def interpolation_cls(
        self,
        *,
        t0: _Time,
        t1: _Time,
        dense: dict,
        initial_state: _State,
        operands: tuple,
    ) -> _ProjectedSample:
        """Wrap the native interpolant with the same event handling as a step.

        Args:
            t0: Start time of the accepted interval.
            t1: End time of the interval.
            dense: Native interpolation data.
            initial_state: Projected state at the start of the interval.
            operands: Physical parameters and controls.

        Returns:
            A local evaluator for requested save times.
        """
        native = self.solver.interpolation_cls(t0=t0, t1=t1, **dense)
        return _ProjectedSample(
            native.evaluate, self.project, operands, t0, initial_state
        )

    def order(self, terms: Any) -> int | None:
        """Delegate the order used by the adaptive controller.

        Args:
            terms: System vector field.

        Returns:
            Wrapped solver order.
        """
        return self.solver.order(terms)

    def init(self, terms: Any, t0: _Time, t1: _Time, y0: _State, args: tuple) -> Any:
        """Initialize the wrapped solver.

        Args:
            terms: System vector field.
            t0: Start time.
            t1: End time.
            y0: Consistent initial state.
            args: Physical fields and controls.

        Returns:
            Initial solver history.
        """
        return self.solver.init(terms, t0, t1, y0, args)

    def func(self, terms: Any, t0: _Time, y0: _State, args: tuple) -> _State:
        """Evaluate the wrapped field.

        Args:
            terms: System vector field.
            t0: Evaluation time.
            y0: Trial state.
            args: Physical fields and controls.

        Returns:
            State derivative.
        """
        return self.solver.func(terms, t0, y0, args)

    def step(
        self,
        terms: Any,
        t0: _Time,
        t1: _Time,
        y0: _State,
        args: tuple,
        solver_state: Any,
        made_jump: Any,
    ) -> tuple:
        """Correct a proposal without mutating accepted solver history.

        Args:
            terms: System vector field.
            t0: Start time.
            t1: Trial end time.
            y0: Previous accepted state.
            args: Physical fields and held controls.
            solver_state: Previous internal state.
            made_jump: Caller jump flag. Projection always invalidates the final rate.

        Returns:
            Projected endpoint, local error, interpolant data, history and result.
        """
        y, error, dense, history, result = self.solver.step(
            terms, t0, t1, y0, args, solver_state, jnp.asarray(True)
        )
        projected = self.project(t1, y, args, t0, y0)
        if error is not None:
            error = jax.tree.map(
                lambda e, value: jnp.where(jnp.isfinite(value), e, jnp.inf),
                error,
                projected,
            )
        return (
            projected,
            error,
            {"dense": dense, "initial_state": y0, "operands": args},
            history,
            result,
        )


@dataclass(frozen=True, eq=False)
class DiffraxIntegrator(ConstrainedIntegrator):
    """Integrate homogeneous JAX worlds with independent adaptive steps.

    Attributes:
        runtime: Runtime that owns the batched operands.
        method: Diffrax configuration used for every interval.
        dt: Initial trial step in seconds for a fresh solve.
        single: Runtime used inside the vectorized single world solve.
    """

    runtime: ModelRuntime
    method: Diffrax
    dt: float
    single: ModelRuntime = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate the adaptive method and prepare one world for vectorization.

        Returns:
            None. Initialize the single world runtime for adaptive stages.
        """
        runtime, method, dt = self.runtime, self.method, self.dt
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
        single = runtime.models[0].prepare(
            backend="jax",
            device="cpu"
            if primary_device(runtime.device).platform == "cpu"
            else f"cuda:{primary_device(runtime.device).id}",
            num_worlds=1,
            dtype=runtime.dtype,
            forward_dynamics_solver=runtime.forward_dynamics_solver,
        )
        single.query("state_derivative")
        object.__setattr__(self, "single", single)

    def step(self, *args: Any, **kwargs: Any) -> Never:
        """Reject an adaptive step without a requested horizon.

        Args:
            *args: Positional step operands.
            **kwargs: Named step options.

        Returns:
            Never returns normally.

        Raises:
            UnsupportedQueryError: Adaptive integration requires rollout or resume.
        """
        raise UnsupportedQueryError("Use rollout or resume for Diffrax")

    def rollout(
        self,
        params: Parameters,
        state: State,
        control: Control | None = None,
        *,
        duration: float,
        save_dt: float | None = None,
        save_at: Sequence[float] | None = None,
        errors: ErrorPolicy = "raise",
    ) -> Rollout | tuple[Rollout, Status]:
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
            Rollout containing saved samples and the independent endpoint,
            paired with per-world status when errors is "return".

        Raises:
            ValueError: If the operands, recording schedule or error policy are invalid.
            NumericalError: If a world fails and errors is "raise".
        """
        return self._run(
            params, state, control, duration, save_dt, save_at, errors, None
        )

    def resume(
        self,
        continuation: Continuation,
        params: Parameters,
        control: Control | None = None,
        *,
        duration: float,
        save_dt: float | None = None,
        save_at: Sequence[float] | None = None,
        errors: ErrorPolicy = "raise",
    ) -> Rollout | tuple[Rollout, Status]:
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
            Rollout for the new interval with updated restart data, paired
            with per-world status when errors is "return".

        Raises:
            ValueError: If the checkpoint, operands, schedule or policy are invalid.
            NumericalError: If a world fails and errors is "raise".
        """
        if continuation.signature is not self or not isinstance(
            continuation.solver_state, DiffraxRestartState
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
        self,
        params: Parameters,
        state: State,
        control: Control | None,
        duration: float,
        save_dt: float | None,
        save_at: Sequence[float] | None,
        errors: ErrorPolicy,
        checkpoint: Continuation | None,
    ) -> Rollout | tuple[Rollout, Status]:
        """Vectorize independent solves and preserve the actual endpoint.

        Args:
            params: Physical parameters for the runtime.
            state: Plant and actuator state at the start of the interval.
            control: Held command or None for default commands.
            duration: Elapsed seconds to integrate.
            save_dt: Optional sampling period in seconds.
            save_at: Optional explicit offsets in seconds.
            errors: Raise on the host or return status arrays.
            checkpoint: Previous endpoint and history, or None for a fresh solve.

        Returns:
            Rollout with world and sample axes first, optionally paired with
            status. Failed worlds have NaN state values.

        Raises:
            ValueError: If a runtime, schedule or error policy is invalid.
            NumericalError: If the host checks a failed solve.
        """
        run, method = self.runtime, self.method
        if errors not in ("raise", "return"):
            raise ValueError("Choose errors='raise' or errors='return'")
        if control is None:
            control = run.control()
        if any(x.runtime is not run for x in (params, state, control)):
            raise ValueError("Operands must belong to this runtime")
        ts = jnp.asarray(offsets(duration, save_dt, save_at), dtype=run.dtype)
        model = run.models[0]

        def make_state(runtime: ModelRuntime, t: jax.Array, y: _State) -> State:
            """Reassemble clock and continuous fields without copying leaves.

            Args:
                runtime: Owner of the reconstructed state.
                t: Times in seconds with a world axis and optional sample axis.
                y: Configuration, velocity and actuator arrays in the same order.

            Returns:
                State with a trailing singleton dimension on the clock.
            """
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

        def project(
            t: jax.Array,
            y: _State,
            args: tuple[Parameters, Control],
            t0: jax.Array | None = None,
            y0: _State | None = None,
        ) -> _State:
            """Project an adaptive trial or interpolated sample.

            Args:
                t: Current time.
                y: Unbatched candidate.
                args: Selected physical fields and control.
                t0: Start time of an endpoint proposal.
                y0: Initial state for locating a stop.

            Returns:
                Consistent mechanical fields and unchanged actuator memory.
            """
            trial_state = make_state(
                self.single, t[None], jax.tree.map(lambda a: a[None], y)
            )
            initial_state = (
                make_state(self.single, t0[None], jax.tree.map(lambda a: a[None], y0))
                if y0 is not None
                else None
            )
            corrected, check = self.project_trial_state(
                args[0], trial_state, initial_state=initial_state
            )
            return tuple(
                jnp.where(check.code[0] == 0, a[0], jnp.nan)
                for a in (corrected.q, corrected.v, corrected.actuator_state)
            )

        def field(t: jax.Array, y: _State, args: tuple[Parameters, Control]) -> _State:
            """Evaluate the coupled vector field for one world.

            Args:
                t: Scalar time in seconds.
                y: Configuration, velocity and actuator state without a world axis.
                args: Single world parameters and control.

            Returns:
                Configuration rates, accelerations and actuator rates, or NaNs
                on a failed mechanical evaluation.
            """
            p, u = args
            if run.has_constraints:
                y = project(t, y, args)
            x = make_state(self.single, t[None], jax.tree.map(lambda a: a[None], y))
            rate, status = self.single.state_derivative(p, x, u, errors="return")
            return tuple(jnp.where(status.code[0] == 0, a[0], jnp.nan) for a in rate)

        def solve(
            i: jax.Array,
        ) -> tuple[jax.Array, _State, DiffraxRestartState, jax.Array]:
            """Integrate one world with its own controller history.

            Args:
                i: World index in the original batch.

            Returns:
                Absolute times, continuous states, restart data and status code.
                The final time and state entries hold the endpoint.
            """

            def select(data: _Operands, container_type: type[_Operands]) -> _Operands:
                """Select shared or world specific input rows.

                Args:
                    data: Batched parameters or control.
                    container_type: Container class to bind to the single world runtime.

                Returns:
                    Container with a leading dimension of one on each leaf.
                """
                return container_type(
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
            operands = (select(params, Parameters), select(control, Control))
            solver = method.solver
            if run.has_constraints:
                solver = _ProjectedSolver(solver, project)
                y0 = project(t0, y0, operands)
            sol = dfx.diffeqsolve(
                dfx.ODETerm(field),
                solver,
                t0=t0,
                t1=t0 + duration,
                dt0=dt,
                y0=y0,
                args=operands,
                stepsize_controller=_StepSizeRecorder(method.stepsize_controller),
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
            history = DiffraxRestartState(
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
            values = sol.ys
            if run.has_constraints:
                # SaveAt(ts=..., t1=True) can return the same time twice.
                # Use the accepted endpoint after projection for both samples.
                values = jax.tree.map(
                    lambda field: jnp.where(
                        (sol.ts == sol.ts[-1])[:, None], field[-1], field
                    ),
                    values,
                )
                valid = jnp.all(jnp.isfinite(jnp.concatenate(values, axis=1)))
                code = jnp.where(
                    (code == 0) & ~valid, int(StatusCode.NO_CONVERGENCE), code
                )
            return sol.ts, values, history, code

        times, values, hist, codes = jax.vmap(solve)(jnp.arange(run.num_worlds))
        status = make_status(codes, OPERATION_IDS["diffrax"])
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
