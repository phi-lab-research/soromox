"""Partitioned updates for mechanical configurations and velocities."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .fixed import FixedStepIntegrator
from .protocols import StateUpdates

if TYPE_CHECKING:
    from ..runtime import ModelRuntime


@dataclass(frozen=True)
class _PartitionedEuler:
    """Advance velocity and continuous memory before retracting configuration."""

    rate_count = 1
    trial_count = 1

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
        """Evaluate rates once, then drift with the updated velocity.

        Args:
            state: Initial state or its symbolic representation.
            dt: Duration in seconds.
            rates: Evaluate the coupled derivative at a state and rate slot.
            updates: Backend or symbolic state operations.
            trial: Private output buffer lookup.

        Returns:
            Complete candidate for a single commit.
        """
        rate = rates(state, 0)
        return updates.partitioned_step(state, rate, dt, out=trial(0))


def compose_partitioned_step(
    kick: Callable, drift: Callable, state: Any, rate: Any, dt: float, *, out: Any
) -> Any:
    """Compose the two updates of a partitioned Euler step.

    Args:
        kick: Advance velocity and continuous memory.
        drift: Retract configuration using the updated velocity.
        state: Initial mechanical and actuator state.
        rate: Coupled derivative evaluated once at the initial state.
        dt: Duration in seconds.
        out: Optional private trial storage.

    Returns:
        Complete candidate state for the step.
    """
    return drift(state, kick(state, rate, dt, out=out), dt)


@dataclass(frozen=True)
class SemiImplicitEuler(_PartitionedEuler):
    """Evaluate all forces explicitly and retract with the updated velocity."""


@dataclass(frozen=True)
class LinearlyImplicitEuler(_PartitionedEuler):
    """Integrate linear passive stiffness and damping implicitly with one solve.

    With step duration h, solve (M + h D + h² K) a = f - h K v, where
    f is the net force at the input state. Update velocity by h a and
    retract with the new velocity. Continuous actuator rates stay explicit.
    This first order IMEX method adds numerical damping to stiff modes.
    """

    uses_implicit_passive_forces = True
