"""Structural contracts for numerical methods and bound integrators."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypeVar, runtime_checkable

from ..arrays import Control, Parameters, State
from ..status import Status
from .rollout import Continuation, Rollout

if TYPE_CHECKING:
    from ..runtime import ModelRuntime


@runtime_checkable
class Integrator(Protocol):
    """Operations bound to one runtime, integration method and step size.

    Methods must reject unsupported operations explicitly. Preserve the last
    accepted state of failed worlds and return diagnostics in caller order.
    """

    def step(
        self,
        params: Parameters,
        state: State,
        control: Control | None = None,
        *,
        errors: Literal["raise", "return"] = "raise",
        out: State | None = None,
    ) -> State | tuple[State, Status]:
        """Advance one fixed step or raise UnsupportedQueryError.

        Args:
            params: Physical parameters.
            state: Last accepted state.
            control: Commands held over this step.
            errors: Raise at the host or return device diagnostics.
            out: Independent destination when supported.

        Returns:
            Accepted state and, when requested, status.
        """
        ...

    def rollout(
        self,
        params: Parameters,
        state: State,
        control: Control | None = None,
        *,
        duration: float,
        save_dt: float | None = None,
        save_at: Sequence[float] | None = None,
        errors: Literal["raise", "return"] = "raise",
    ) -> Rollout | tuple[Rollout, Status]:
        """Advance to the requested horizon.

        Args:
            params: Physical parameters.
            state: Initial plant and actuator state.
            control: Commands held over the interval.
            duration: Elapsed seconds.
            save_dt: Uniform recording period.
            save_at: Explicit recording offsets instead of a period.
            errors: Raise at the host or return device diagnostics.

        Returns:
            Samples, accepted continuation and optional status.
        """
        ...

    def resume(
        self,
        continuation: Continuation,
        params: Parameters,
        control: Control | None = None,
        *,
        duration: float,
        save_dt: float | None = None,
        save_at: Sequence[float] | None = None,
        errors: Literal["raise", "return"] = "raise",
    ) -> Rollout | tuple[Rollout, Status]:
        """Resume from an accepted endpoint owned by this integrator.

        Args:
            continuation: State, valid rows and numerical history.
            params: Physical parameters of the continued system.
            control: Commands held over the continuation.
            duration: Additional seconds.
            save_dt: Uniform recording period.
            save_at: Recording offsets relative to the checkpoint.
            errors: Raise at the host or return device diagnostics.

        Returns:
            New samples, continuation and optional status.
        """
        ...


SolverT = TypeVar("SolverT", bound=Integrator, covariant=True)


@runtime_checkable
class IntegrationMethod(Protocol[SolverT]):
    """A method description that binds once before tracing or launch."""

    def bind(self, runtime: ModelRuntime, *, dt: float) -> SolverT:
        """Resolve required operations and validate support.

        Args:
            runtime: Prepared model, world layout, backend and device.
            dt: Fixed step duration or initial adaptive step in seconds.

        Returns:
            A solver implementing the integrator contract.

        Raises:
            UnsupportedQueryError: The runtime cannot execute this method.
        """
        ...


class StateUpdates(Protocol):
    """Numerical or symbolic primitives used by fixed step operators."""

    def combine(
        self,
        state: Any,
        dt: float,
        stages: list,
        weights: tuple[float, ...],
        *,
        elapsed: float,
        out: Any,
    ) -> Any:
        """Combine weighted derivatives relative to the input state.

        Args:
            state: Original continuous state.
            dt: Step duration.
            stages: Available coupled rates.
            weights: One coefficient per rate.
            elapsed: Offset of the trial clock from the initial time.
            out: Optional private trial storage.

        Returns:
            Trial state with its own time and continuous memory.
        """
        ...

    def partitioned_step(self, state: Any, rate: Any, dt: float, *, out: Any) -> Any:
        """Advance velocity and memory, then retract with the new velocity.

        Args:
            state: Accepted state.
            rate: Coupled derivative at the start of the interval.
            dt: Step duration in seconds.
            out: Optional private trial storage.

        Returns:
            Complete trial state.
        """
        ...

    def kick(self, state: Any, rate: Any, dt: float, *, out: Any) -> Any:
        """Update velocity and continuous memory.

        Args:
            state: Original state.
            rate: Coupled derivative at the interval start.
            dt: Step duration.
            out: Optional private trial storage.

        Returns:
            Updated fields for the following drift.
        """
        ...

    def drift(self, state: Any, updated: Any, dt: float) -> Any:
        """Retract the original configuration with updated velocity.

        Args:
            state: Original state.
            updated: Private result of the velocity and memory update.
            dt: Step duration.

        Returns:
            Complete candidate state.
        """
        ...


class StepOperator(Protocol):
    """Describe a single proposal and its static workspace requirements.

    Each rate and trial slot is private until the proposal is committed.
    A backend can prepare these operations once and replay them on new data.
    """

    @property
    def rate_count(self) -> int:
        """Number of simultaneous derivative buffers."""
        ...

    @property
    def trial_count(self) -> int:
        """Number of candidate state buffers, including the endpoint."""
        ...

    def propose(
        self,
        state: Any,
        dt: float,
        *,
        rates: Callable,
        updates: StateUpdates,
        trial: Callable,
    ) -> Any:
        """Describe the numerical advance without committing any world.

        Args:
            state: Accepted state or symbolic input.
            dt: Duration in seconds.
            rates: Evaluate the coupled derivative at a state and rate slot.
            updates: Backend or symbolic state operations.
            trial: Look up a private state buffer by slot, or return None.

        Returns:
            Candidate endpoint before validation and rollback.
        """
        ...
