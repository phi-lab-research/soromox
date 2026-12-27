"""Backbone increments at material sites and integration nodes."""

import jax.numpy as jnp
import numpy as np
from jax import Array

from ...mechanics import serial as s
from .magnus import increment
from .strain import basis


def eval_link_motion(
    plan: s.Traversal, steps: Array, params: Array, q: Array, coordinates: Array
) -> tuple[Array, Array]:
    """Clip the last interval to each requested reference coordinate.

    Args:
        plan: Basis layout.
        steps: Traversal rows.
        params: Packed physical fields.
        q: Configuration.
        coordinates: Endpoints in meters or link fractions.

    Returns:
        One six-component increment per traversal row and a scalar
        validity flag. Constant strain integrates over the clipped length.
        Variable strain uses the two Gauss points of the clipped interval.
    """
    field = steps[:, s.FIELD].astype(int)
    rod = steps[:, s.KIND] == s.BACKBONE
    length = jnp.where(rod, params[field], 1.0)
    end = jnp.where(steps[:, s.METRIC] > 0, coordinates / length, coordinates)
    valid = jnp.all((length > 0) & (end >= 0) & (end <= 1))
    lo = steps[:, s.LOWER]
    span = jnp.clip(end, lo, steps[:, s.UPPER]) - lo
    reference = params[field[:, None] + 1 + jnp.arange(6)]
    planes = np.flatnonzero(plan.steps[:, s.XY])
    if len(planes):
        valid &= jnp.all(reference[planes][:, jnp.array([0, 1, 5])] == 0.0)

    constant = np.flatnonzero(
        (plan.steps[:, s.KIND] == s.BACKBONE) & (plan.steps[:, s.DEGREE] == 0)
    )
    variable = np.flatnonzero(plan.steps[:, s.DEGREE] > 0)
    result = jnp.zeros_like(reference)
    if len(constant):
        rows = plan.steps[constant]
        cols = np.arange(len(plan.components))
        active = (cols >= rows[:, s.START, None]) & (cols < rows[:, s.STOP, None])
        selector = active[:, None, :] & (np.arange(6)[:, None] == plan.components)
        strain = reference[constant] + jnp.asarray(selector, dtype=q.dtype) @ q
        result = result.at[constant].set(
            strain * (length[constant] * span[constant])[:, None]
        )
    if len(variable):
        left = (
            reference[variable]
            + basis(
                plan,
                steps[variable],
                lo[variable] + span[variable] * (0.5 - 3**0.5 / 6),
            )
            @ q
        )
        right = (
            reference[variable]
            + basis(
                plan,
                steps[variable],
                lo[variable] + span[variable] * (0.5 + 3**0.5 / 6),
            )
            @ q
        )
        result = result.at[variable].set(
            increment(length[variable] * span[variable], left, right)
        )
    return result, valid
