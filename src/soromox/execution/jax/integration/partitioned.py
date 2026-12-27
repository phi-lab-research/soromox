"""Functional velocity and configuration updates for JAX."""

from jax import Array

from ...actuation.queries import StateDerivative
from ...arrays import State
from ...queries import UnsupportedQueryError
from .state_updates import candidate


def kick(
    state: State, rate: StateDerivative, dt: float, *, out: State | None = None
) -> tuple[Array, Array]:
    """Advance velocity and actuator memory from the same initial rates.

    Args:
        state: Accepted state.
        rate: Configuration, velocity and actuator rates.
        dt: Step duration in seconds.
        out: Must be None for a functional JAX update.

    Returns:
        Updated velocity and actuator arrays in that order.

    Raises:
        UnsupportedQueryError: If out is supplied.
    """
    if out is not None:
        raise UnsupportedQueryError("JAX does not accept out")
    return (
        state.v + dt * rate.v_dot,
        state.actuator_state + dt * rate.actuator_state_dot,
    )


def drift(state: State, updated: tuple[Array, Array], dt: float) -> State:
    """Finish a trial by retracting with the updated velocity.

    Args:
        state: Accepted state supplying the original configuration.
        updated: Private fields from the kick.
        dt: Step duration in seconds.

    Returns:
        New trial state with the retracted configuration and advanced clock.
    """
    velocity, memory = updated
    q = state.runtime.retract_configuration(state.q, dt * velocity)
    return candidate(state, q, velocity, memory, dt)
