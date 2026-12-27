"""Functional state construction for JAX trial updates."""

from typing import Any

from ...arrays import State


def candidate(state: State, q: Any, v: Any, memory: Any, elapsed: float) -> State:
    """Build a trial with the original layout and an independent clock.

    Args:
        state: Accepted state.
        q: Trial configuration.
        v: Trial velocity.
        memory: Continuous actuator state.
        elapsed: Time offset in seconds.

    Returns:
        Trial state in native precision.
    """
    values = {"q": q, "v": v, "actuator_state": memory, "time": state.time + elapsed}
    return State(state.runtime, {key: values[key[2]] for key in state._leaves})
