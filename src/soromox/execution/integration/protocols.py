"""Structural contracts for numerical methods and bound integrators."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal, Protocol, TypeVar, runtime_checkable

from ..arrays import Control, Parameters, State
from ..status import Status

if TYPE_CHECKING:
    from ..runtime import ModelRuntime
    from .fixed import Continuation, Rollout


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
