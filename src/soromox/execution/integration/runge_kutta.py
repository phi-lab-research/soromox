"""Explicit Runge–Kutta tableaus and their coupled stage sequence."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import isclose, isfinite
from typing import TYPE_CHECKING, Any

from .fixed import FixedStepIntegrator
from .protocols import StateUpdates

if TYPE_CHECKING:
    from ..runtime import ModelRuntime


RK4_WEIGHTS = (1 / 6, 1 / 3, 1 / 3, 1 / 6)


@dataclass(frozen=True, kw_only=True)
class ExplicitRungeKutta:
    """Specify an explicit method with the first rate at the initial state.

    Args:
        stages: Rows of lengths one through the number of additional stages.
            Each row combines earlier rates. Its sum sets the trial time.
        weights: Final coefficient for each rate, summing to one.
    """

    stages: tuple[tuple[float, ...], ...]
    weights: tuple[float, ...]

    def __post_init__(self) -> None:
        """Validate and freeze the tableau before binding a runtime."""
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
        object.__setattr__(self, "stages", rows)
        object.__setattr__(self, "weights", weights)

    @property
    def rate_count(self) -> int:
        """Number of rate evaluations retained for the final sum."""
        return len(self.weights)

    @property
    def trial_count(self) -> int:
        """Intermediate states plus the endpoint."""
        return len(self.stages) + 1

    def bind(self, runtime: ModelRuntime, *, dt: float) -> FixedStepIntegrator:
        """Prepare a fixed step using this operator.

        Args:
            runtime: Prepared model and backend.
            dt: Step duration in seconds.

        Returns:
            Bound integrator with its own continuation and scratch storage.
        """
        return FixedStepIntegrator(runtime, dt, self)

    def propose(
        self,
        state: Any,
        dt: float,
        *,
        rates: Callable,
        updates: StateUpdates,
        trial: Callable,
    ) -> Any:
        """Evaluate trial rates and combine them at the endpoint.

        Args:
            state: Initial state or its symbolic representation.
            dt: Duration in seconds.
            rates: Evaluate the coupled derivative at a state and rate slot.
            updates: Backend or symbolic state operations.
            trial: Private output buffer lookup.

        Returns:
            Complete candidate for a single commit.
        """
        stages = self._evaluate_stages(state, dt, rates, updates, trial)
        return updates.combine(
            state, dt, stages, self.weights, elapsed=dt, out=trial(len(self.stages))
        )

    def _evaluate_stages(
        self,
        state: Any,
        dt: float,
        rates: Callable,
        updates: StateUpdates,
        trial: Callable,
    ) -> list:
        """Evaluate all coupled rates before forming or committing an endpoint.

        Args:
            state: Initial configuration and continuous state.
            dt: Duration of the interval.
            rates: Coupled rate evaluation with stage diagnostics.
            updates: Backend operations for intermediate proposals.
            trial: Private buffer lookup for each intermediate stage.

        Returns:
            Rates in tableau order, including the initial rate.
        """
        stages = [rates(state, 0)]
        for index, row in enumerate(self.stages):
            candidate = updates.combine(
                state, dt, stages, row, elapsed=dt * sum(row), out=trial(index)
            )
            stages.append(rates(candidate, index + 1))
        return stages


class RK4(ExplicitRungeKutta):
    """Classical fourth order method with four coupled evaluations."""

    def __init__(self) -> None:
        """Use the classical explicit tableau."""
        super().__init__(
            stages=((0.5,), (0.0, 0.5), (0.0, 0.0, 1.0)), weights=RK4_WEIGHTS
        )
