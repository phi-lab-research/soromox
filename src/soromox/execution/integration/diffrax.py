"""Adaptive integration method description without runtime backend imports."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..queries import UnsupportedQueryError

if TYPE_CHECKING:
    import diffrax as dfx

    from ..jax.integration.diffrax import DiffraxIntegrator
    from ..runtime import ModelRuntime


@dataclass(frozen=True, kw_only=True)
class Diffrax:
    """Adaptive JAX integration over a requested interval.

    Args:
        solver: Explicit Diffrax solver such as Tsit5.
        stepsize_controller: Diffrax PID controller with numerical tolerances.
        adjoint: Diffrax strategy matching the required derivative direction.
        max_steps: Positive bound on attempted steps per world.
    """

    solver: dfx.AbstractSolver
    """Explicit method used independently in each world."""
    stepsize_controller: dfx.AbstractStepSizeController
    """Adaptive step size policy and tolerances."""
    adjoint: dfx.AbstractAdjoint
    """Differentiation strategy used by the Diffrax solve."""
    max_steps: int = 4096
    """Attempt limit per world and interval, including rejected trials."""

    def bind(self, runtime: ModelRuntime, *, dt: float) -> DiffraxIntegrator:
        """Prepare an adaptive rollout for JAX.

        Args:
            runtime: Prepared model and backend.
            dt: Initial trial step duration in seconds.

        Returns:
            Adaptive integrator with continuation support.

        Raises:
            ValueError: If dt or the step budget is invalid.
            UnsupportedQueryError: If the backend, solver, controller or adjoint
                cannot provide the requested integration.
        """
        if runtime.backend != "jax" or runtime._ops.DiffraxIntegrator is None:
            raise UnsupportedQueryError("Diffrax requires JAX and the diffrax package")
        return runtime._ops.DiffraxIntegrator(runtime, self, dt)
