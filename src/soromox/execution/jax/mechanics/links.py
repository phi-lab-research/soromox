"""Backbone increments at material sites and integration nodes."""

import jax.numpy as jnp
import numpy as np
from jax import Array

from ...mechanics import traversal
from .magnus import increment
from .strain_basis import eval_strain_basis


def eval_link_motion(
    plan: traversal.Traversal, steps: Array, params: Array, q: Array, coordinates: Array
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
    field = steps[:, traversal.FIELD].astype(int)
    rod = steps[:, traversal.KIND] == traversal.BACKBONE
    length = jnp.where(rod, params[field], 1.0)
    end = jnp.where(steps[:, traversal.METRIC] > 0, coordinates / length, coordinates)
    valid = jnp.all((length > 0) & (end >= 0) & (end <= 1))
    lo = steps[:, traversal.LOWER]
    span = jnp.clip(end, lo, steps[:, traversal.UPPER]) - lo
    reference = params[field[:, None] + 1 + jnp.arange(6)]
    planar_indices = np.flatnonzero(plan.steps[:, traversal.IS_PLANAR])
    if len(planar_indices):
        valid &= jnp.all(reference[planar_indices][:, jnp.array([0, 1, 5])] == 0.0)

    constant_indices = np.flatnonzero(
        (plan.steps[:, traversal.KIND] == traversal.BACKBONE)
        & (plan.steps[:, traversal.VARIABLE] == 0)
    )
    variable_indices = np.flatnonzero(plan.steps[:, traversal.VARIABLE] > 0)
    result = jnp.zeros_like(reference)
    if len(constant_indices):
        rows = plan.steps[constant_indices]
        cols = np.arange(len(plan.basis.components))
        active = (cols >= rows[:, traversal.START, None]) & (
            cols < rows[:, traversal.STOP, None]
        )
        selector = active[:, None, :] & (np.arange(6)[:, None] == plan.basis.components)
        delta = jnp.asarray(selector, dtype=q.dtype) @ q
        if plan.steps[:, traversal.NORMALIZE].any():
            scale = jnp.where(rows[:, traversal.NORMALIZE], length[constant_indices], 1)
            delta = delta.at[:, :3].divide(scale[:, None])
        strain = reference[constant_indices] + delta
        result = result.at[constant_indices].set(
            strain * (length[constant_indices] * span[constant_indices])[:, None]
        )
    if len(variable_indices):
        left = (
            reference[variable_indices]
            + eval_strain_basis(
                plan,
                steps[variable_indices],
                lo[variable_indices] + span[variable_indices] * (0.5 - 3**0.5 / 6),
                params,
                traversal.LEFT,
            )
            @ q
        )
        right = (
            reference[variable_indices]
            + eval_strain_basis(
                plan,
                steps[variable_indices],
                lo[variable_indices] + span[variable_indices] * (0.5 + 3**0.5 / 6),
                params,
                traversal.RIGHT,
            )
            @ q
        )
        result = result.at[variable_indices].set(
            increment(length[variable_indices] * span[variable_indices], left, right)
        )
    return result, valid
