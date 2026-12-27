"""Adaptive integration method description without runtime backend imports."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..queries import UnsupportedQueryError

if TYPE_CHECKING:
    from ..jax.integration.diffrax import Adaptive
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

    solver: Any
    stepsize_controller: Any
    adjoint: Any
    max_steps: int = 4096

    def bind(self, runtime: ModelRuntime, *, dt: float) -> Adaptive:
        """Prepare an adaptive rollout for JAX.

        Args:
            runtime: Prepared model and backend.
            dt: Initial trial step duration in seconds.

        Returns:
            Adaptive integrator with continuation support.

        Raises:
            UnsupportedQueryError: The runtime cannot execute Diffrax.
        """
        if runtime.backend != "jax" or runtime._ops.Adaptive is None:
            raise UnsupportedQueryError("Diffrax requires JAX and the diffrax package")
        return runtime._ops.Adaptive(runtime, self, dt)
