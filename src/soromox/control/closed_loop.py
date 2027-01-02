"""Sampled and continuous feedback on a bound integrator."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING, Any

from ..execution.arrays import Control, Parameters, State
from ..execution.integration.fixed import FixedStepIntegrator, ticks
from ..execution.queries import ErrorPolicy, UnsupportedQueryError

if TYPE_CHECKING:
    from .controllers import Controller, ControllerState, Gains, Reference


@dataclass(frozen=True, eq=False)
class ClosedLoop:
    """Bind feedback to the integration clock.

    Args:
        integrator: Bound plant method.
        controller: Prepared law for the same runtime.
        control_dt: Sampling period in seconds, or None for continuous evaluation.
    """

    integrator: Any
    controller: Controller
    control_dt: float | None

    def __post_init__(self) -> None:
        """Check the plant and clock relationship."""
        if self.integrator.runtime is not self.controller.runtime:
            raise ValueError("Controller and integrator must share a runtime")
        if self.control_dt is not None:
            if not isfinite(self.control_dt) or self.control_dt <= 0:
                raise ValueError("control_dt must be positive and finite")
            if isinstance(self.integrator, FixedStepIntegrator):
                ticks(self.control_dt, self.integrator.dt)

    def step(
        self,
        params: Parameters,
        gains: Gains,
        state: State,
        memory: ControllerState,
        reference: Reference,
        *,
        nominal_params: Parameters | None = None,
        errors: ErrorPolicy = "raise",
        out: tuple | None = None,
    ) -> Any:
        """Advance one control period or one step of continuous feedback.

        Args:
            params: Plant parameters.
            gains: Controller gains.
            state: Measured plant state.
            memory: Controller state.
            reference: Target values.
            nominal_params: Optional independent nominal model parameters.
            errors: Raise on failure or return diagnostics.
            out: Independent Warp state, memory and optional held command buffers.

        Returns:
            Next plant and controller states, plus the held command for sampled
            control. With return mode, pair the result with status.
        """
        solver = self.integrator
        if errors not in ("raise", "return"):
            raise ValueError("Choose errors='raise' or errors='return'")
        if not isinstance(solver, FixedStepIntegrator):
            raise UnsupportedQueryError("Adaptive feedback requires rollout")
        run = solver.runtime
        if out is not None and (
            run.backend != "warp" or len(out) != 2 + int(self.control_dt is not None)
        ):
            raise ValueError("Expected Warp output storage for each result")
        if self.control_dt is None:

            def stage(current: State) -> tuple[Control, Any]:
                """Evaluate the law on one projected trial state.

                Args:
                    current: Stage state.

                Returns:
                    Command and diagnostics.
                """
                return self.controller.evaluate(
                    params,
                    gains,
                    current,
                    memory,
                    reference,
                    nominal_params=nominal_params,
                )

            x, status = solver._advance(params, state, None, feedback=stage)
            result = (x, memory)
        else:
            (held, next_memory), status = self.controller.step(
                params,
                gains,
                state,
                memory,
                reference,
                nominal_params=nominal_params,
                dt=self.control_dt,
                errors="return",
            )
            trajectory, check = solver._run(
                params,
                state,
                held,
                self.control_dt,
                None,
                None,
                "return",
                run._ops.feedback.valid(status),
            )
            status = run._ops.merge_status(status, check)
            result = (trajectory.continuation.state, next_memory, held)
        if out is not None:
            run._ops.feedback.store(result, out)
            result = out
        if errors == "return":
            return result, status
        status.raise_if_failed()
        return result
