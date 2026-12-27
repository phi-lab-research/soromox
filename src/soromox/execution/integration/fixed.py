"""Fixed steps, recording schedules and accepted endpoints."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isclose, isfinite
from threading import local
from typing import TYPE_CHECKING, Any, NamedTuple

from ..actuation import queries as actuation
from ..arrays import State
from ..queries import UnsupportedQueryError

if TYPE_CHECKING:
    from ..runtime import ModelRuntime


RK4_WEIGHTS = (1 / 6, 1 / 3, 1 / 3, 1 / 6)


@dataclass(frozen=True)
class SemiImplicitEuler:
    """Update rates explicitly and use the new velocity for configuration."""

    def bind(self, runtime: ModelRuntime, *, dt: float) -> FixedStepIntegrator:
        """Bind a single stage with a velocity update before retraction.

        Args:
            runtime: Prepared model and backend.
            dt: Step duration in seconds.

        Returns:
            Fixed integrator sharing the runtime's state derivative.
        """
        return FixedStepIntegrator(
            runtime, dt, stages=(), weights=(1.0,), semi_implicit=True
        )


@dataclass(frozen=True)
class RK4:
    """Classical four stage Runge–Kutta for all continuous fields."""

    def bind(self, runtime: ModelRuntime, *, dt: float) -> FixedStepIntegrator:
        """Bind the classical fourth order tableau.

        Args:
            runtime: Prepared model and backend.
            dt: Step duration in seconds.

        Returns:
            Fixed integrator with four coupled derivative evaluations.
        """
        return FixedStepIntegrator(
            runtime,
            dt,
            stages=((0.5,), (0.0, 0.5), (0.0, 0.0, 1.0)),
            weights=RK4_WEIGHTS,
        )


@dataclass(frozen=True)
class Continuation:
    """Accepted state and numerical history independent of the save grid.

    Args:
        signature: Integrator owning this checkpoint.
        state: Accepted endpoint with per-world clocks.
        valid: Boolean mask in global world order.
        solver_state: Adaptive history, absent for fixed steps.
    """

    signature: Any
    state: State
    valid: Any
    solver_state: Any = None


class Rollout(NamedTuple):
    """World first saved times, states and the independent continuation."""

    times: Any
    state: State
    continuation: Continuation


def ticks(value, dt, *, allow_zero=False):
    """Convert an elapsed time to an exact number of integration steps.

    Args:
        value: Requested seconds.
        dt: Fixed step in seconds.
        allow_zero: Permit the initial sample.

    Returns:
        Number of steps.
    """
    if not isfinite(value) or value < 0 or (not allow_zero and value == 0):
        raise ValueError("Expected a positive finite duration or period")
    count = round(value / dt)
    if not isclose(value, count * dt, rel_tol=1e-12) or (not allow_zero and count == 0):
        raise ValueError(
            f"{value} must align with dt={dt}, nearest multiple is {count * dt}"
        )
    return count


def schedule(dt, duration, save_dt, save_at):
    """Separate requested samples from the final accepted endpoint.

    Args:
        dt: Integration step.
        duration: Elapsed time.
        save_dt: Optional uniform output period.
        save_at: Optional explicit output offsets.

    Returns:
        Step count and selected endpoint indices.
    """
    n = ticks(duration, dt)
    if save_at is not None:
        if save_dt is not None:
            raise ValueError("Choose either save_dt or save_at")
        ids = tuple(ticks(t, dt, allow_zero=True) for t in save_at)
        if not ids or ids[-1] > n or any(a >= b for a, b in zip(ids, ids[1:])):
            raise ValueError("save_at must increase strictly within the duration")
    elif save_dt is not None:
        ids = (*range(0, n, ticks(save_dt, dt)), n)
    else:
        ids = (n,)
    return n, ids


@dataclass(frozen=True, eq=False)
class FixedStepIntegrator:
    """Advance coupled state using explicit Runge–Kutta coefficients.

    The first rate is evaluated at the initial state. Each subsequent row
    combines earlier rates relative to that same state. Row sums determine
    trial time offsets. The final weights advance time by exactly one step.

    Args:
        runtime: Prepared mechanism and world groups.
        dt: Positive step size in seconds.
        stages: Coefficients for stages after the first, with row lengths
            one through the number of additional stages.
        weights: One final weight per rate, summing to one.
        semi_implicit: Use updated velocity for the one-stage Euler method.
    """

    runtime: ModelRuntime
    dt: float
    stages: tuple[tuple[float, ...], ...] = field(kw_only=True)
    weights: tuple[float, ...] = field(kw_only=True)
    semi_implicit: bool = field(default=False, kw_only=True)
    _scratch: local = field(
        default_factory=local, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        """Freeze coefficients and validate the formula before preparing a step."""
        if not isfinite(self.dt) or self.dt <= 0:
            raise ValueError("dt must be positive and finite")
        rows = tuple(tuple(map(float, row)) for row in self.stages)
        weights = tuple(map(float, self.weights))
        for index, row in enumerate(rows, 1):
            if (
                len(row) != index
                or not all(map(isfinite, row))
                or not isfinite(sum(row))
            ):
                raise ValueError(
                    f"Stage {index + 1} requires {index} finite coefficients"
                )
        if len(weights) != len(rows) + 1 or not isclose(
            sum(weights), 1.0, rel_tol=1e-12
        ):
            raise ValueError("Expected one finite weight per stage summing to one")
        if self.semi_implicit and rows:
            raise UnsupportedQueryError("Semi-implicit Euler requires a single stage")
        object.__setattr__(self, "stages", rows)
        object.__setattr__(self, "weights", weights)
        self.runtime.query("state_derivative")

    def _advance(
        self, params, state, control, previous=None, out=None, *, scratch=None
    ):
        """Propose all coupled stages, then commit successful rows together.

        Args:
            params: Runtime physical fields.
            state: Last accepted state.
            control: Held commands.
            previous: Earlier failures to preserve.
            out: Optional Warp destination.
            scratch: Optional rollout storage for stage values and trial states.

        Returns:
            Accepted state and accumulated diagnostics.
        """
        ops = self.runtime._ops
        query = self.runtime.query("state_derivative")

        def rates(current: State, index: int) -> tuple:
            """Evaluate this stage with its own derivative storage.

            Args:
                current: Initial or trial state.
                index: Stage position within the integration formula.

            Returns:
                Coupled state rates and accumulated diagnostics.
            """
            stage = None if scratch is None else scratch.stages[index]
            return actuation.evaluate(
                query, params, current, control, None, "return", stage=stage
            )

        first, status = rates(state, 0)
        if previous is not None and status is not previous:
            status = ops.merge_status(previous, status)
        stages = [first]
        for index, row in enumerate(self.stages):
            trial = ops.integration.advance(
                state,
                self.dt,
                stages,
                row,
                elapsed=self.dt * sum(row),
                out=None if scratch is None else scratch.trials[index],
            )
            stage, diagnostics = rates(trial, index + 1)
            stages.append(stage)
            if diagnostics is not status:
                status = ops.merge_status(status, diagnostics)
        proposal = ops.integration.advance(
            state,
            self.dt,
            stages,
            self.weights,
            elapsed=self.dt,
            semi_implicit=self.semi_implicit,
            out=None if scratch is None else scratch.trials[-1],
        )
        return ops.integration.commit(state, proposal, status, out, scratch=scratch)

    def step(self, params, state, control=None, *, errors="raise", out=None):
        """Advance by the bound dt.

        Args:
            params: Physical parameters.
            state: Current plant and actuator state.
            control: Constant commands over the step.
            errors: Raise at the host or return device diagnostics.
            out: Independent Warp destination.

        Returns:
            Updated state and optionally status. Failed rows retain their inputs.
        """
        if errors not in ("raise", "return"):
            raise ValueError("Choose errors='raise' or errors='return'")
        result, status = self._advance(params, state, control, out=out)
        if errors == "return":
            return result, status
        status.raise_if_failed()
        return result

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
        """Advance with a constant command over a fixed duration.

        Args:
            params: Physical parameters.
            state: Initial plant state.
            control: Constant commands.
            duration: Elapsed seconds.
            save_dt: Regular recording period including both endpoints.
            save_at: Explicit offsets in seconds from the initial state.
            errors: Raise or return status.

        Returns:
            World first samples and the accepted endpoint, optionally with status.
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
        """Continue from an accepted endpoint, independent of previous saves.

        Args:
            continuation: Checkpoint from this integrator.
            params: Same physical parameters.
            control: Same constant commands.
            duration: Additional elapsed seconds.
            save_dt: Regular recording period.
            save_at: Explicit offsets relative to the checkpoint.
            errors: Raise or return status.

        Returns:
            New samples and continuation, optionally with diagnostics.
        """
        if continuation.signature is not self:
            raise ValueError("Continuation belongs to another integrator")
        return self._run(
            params,
            continuation.state,
            control,
            duration,
            save_dt,
            save_at,
            errors,
            continuation.valid,
        )

    def _run(self, params, state, control, duration, save_dt, save_at, errors, valid):
        if errors not in ("raise", "return"):
            raise ValueError("Choose errors='raise' or errors='return'")
        count, ids = schedule(self.dt, duration, save_dt, save_at)
        result, status = self.runtime._ops.integration.rollout(
            self, params, state, control, count, ids, valid
        )
        if errors == "return":
            return result, status
        status.raise_if_failed()
        return result
