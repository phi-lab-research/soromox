"""Backbone increments at material sites and integration nodes."""

import jax.numpy as jnp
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
        Spatial increments and a scalar domain check.
    """
    field = steps[:, s.FIELD].astype(int)
    rod = steps[:, s.KIND] == s.BACKBONE
    length = jnp.where(rod, params[field], 1.0)
    end = jnp.where(steps[:, s.METRIC] > 0, coordinates / length, coordinates)
    valid = jnp.all((length > 0) & (end >= 0) & (end <= 1))
    lo = steps[:, s.LOWER]
    span = jnp.clip(end, lo, steps[:, s.UPPER]) - lo
    reference = params[field[:, None] + 1 + jnp.arange(6)]
    left = reference + basis(plan, steps, lo + span * (0.5 - 3**0.5 / 6)) @ q
    right = reference + basis(plan, steps, lo + span * (0.5 + 3**0.5 / 6)) @ q
    return jnp.where(rod[:, None], increment(length * span, left, right), 0.0), valid
