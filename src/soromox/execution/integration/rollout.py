"""Recorded trajectories and checkpoints shared by integration methods."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple

from ..arrays import State


@dataclass(frozen=True)
class Continuation:
    """Checkpoint for resuming integration at the last accepted endpoint.

    Args:
        signature: Integrator owning this checkpoint.
        state: Accepted endpoint with a clock for each world.
        valid: Boolean mask in global world order.
        solver_state: Method history needed to resume, or None for a method
            that can restart from the accepted state alone.
    """

    signature: Any
    state: State
    valid: Any
    solver_state: Any = None


class Rollout(NamedTuple):
    """Saved trajectory and the checkpoint at the end of the interval.

    Args:
        times: Sample times with the world axis first and sample axis second.
        state: Plant states at the saved times.
        continuation: Checkpoint for resuming even when the last sample
            precedes the accepted endpoint.
    """

    times: Any
    state: State
    continuation: Continuation
