"""Build scalar expressions for state updates requested by a step operator."""

from functools import partial

import numpy as np

from ...integration.partitioned import compose_partitioned_step
from ..math.expressions.spatial import normalize_configuration, retract_configuration

_State = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
_Rate = tuple[np.ndarray, np.ndarray, np.ndarray]


def combine(
    state: _State,
    dt: float,
    stages: list[_Rate],
    weights: tuple[float, ...],
    *,
    elapsed: float,
    out: None,
) -> _State:
    """Apply the operator's weights to symbolic rates.

    Args:
        state: Initial clock, configuration, velocity and continuous memory.
        dt: Step duration in seconds.
        stages: Coupled derivative expressions.
        weights: One coefficient per derivative.
        elapsed: Trial clock offset in seconds.
        out: Always None because expressions own no device buffers.

    Returns:
        Updated symbolic state in the same order.
    """
    time, *initial = state
    fields = list(initial)
    for weight, rate in zip(weights, stages, strict=True):
        if weight:
            fields = [
                x + dx * (dt * weight) for x, dx in zip(fields, rate, strict=True)
            ]
    if len(fields[0]) != len(fields[1]):
        fields[0] = normalize_configuration(fields[0])
    return (time + elapsed, *fields)


def kick(
    state: _State, rate: _Rate, dt: float, *, out: None
) -> tuple[np.ndarray, np.ndarray]:
    """Update the velocity and actuator expressions.

    Args:
        state: Accepted symbolic state.
        rate: Initial derivative expressions.
        dt: Step duration in seconds.
        out: Always None for expression construction.

    Returns:
        Velocity and continuous actuator memory at the endpoint.
    """
    _, _, velocity, memory = state
    return velocity + rate[1] * dt, memory + rate[2] * dt


def drift(state: _State, updated: tuple[np.ndarray, np.ndarray], dt: float) -> _State:
    """Complete a symbolic candidate using the velocity from the kick.

    Args:
        state: Accepted symbolic state.
        updated: Velocity and continuous memory after the kick.
        dt: Step duration in seconds.

    Returns:
        Clock, configuration, velocity and actuator expressions.
    """
    time, q, _, _ = state
    velocity, memory = updated
    return time + dt, retract_configuration(q, velocity, dt), velocity, memory


partitioned_step = partial(compose_partitioned_step, kick, drift)
