"""Functional velocity and configuration updates for JAX."""

from ...queries import UnsupportedQueryError
from .state_updates import candidate


def kick(state, rate, dt, *, out=None):
    """Advance velocity and actuator memory from the same initial rates.

    Args:
        state: Accepted state.
        rate: Configuration, velocity and actuator rates.
        dt: Step duration.
        out: Optional private destination on Warp.

    Returns:
        Updated velocity and actuator storage for the drift.
    """
    if out is not None:
        raise UnsupportedQueryError("JAX does not accept out")
    return (
        state.v + dt * rate.v_dot,
        state.actuator_state + dt * rate.actuator_state_dot,
    )


def drift(state, updated, dt):
    """Finish a trial by retracting with the updated velocity.

    Args:
        state: Accepted state supplying the original configuration.
        updated: Private fields from the kick.
        dt: Step duration.

    Returns:
        Complete trial state.
    """
    velocity, memory = updated
    q = state.runtime.retract(state.q, dt * velocity)
    return candidate(state, q, velocity, memory, dt)
