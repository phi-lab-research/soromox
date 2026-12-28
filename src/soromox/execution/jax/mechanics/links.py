"""Backbone increments at material sites and integration nodes."""

import jax.numpy as jnp
import numpy as np
from jax import Array

from ...mechanics import traversal
from .magnus import increment
from .strain_basis import eval_strain_delta


def eval_link_motion(
    plan: traversal.Traversal, steps: Array, params: Array, q: Array, coordinates: Array
) -> tuple[tuple[Array, ...], Array]:
    """Clip the last interval to each requested reference coordinate.

    Args:
        plan: Basis layout.
        steps: Traversal rows.
        params: Packed physical fields.
        q: Configuration.
        coordinates: Endpoints in meters or link fractions.

    Returns:
        Six-component increments in compact strain groups or one table in
        traversal order, followed by a scalar validity flag. Constant strain
        integrates over the clipped length. Variable strain uses the two
        Gauss points of the clipped interval.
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

    def integrate(indices: np.ndarray, variable: bool) -> Array:
        """Evaluate one batch of constant or variable strain increments.

        Args:
            indices: Backbone rows in the batch.
            variable: Whether to integrate using two Gauss points.

        Returns:
            Exponential coordinates for each clipped interval.
        """
        rows = plan.steps[indices]
        start, width = lo[indices], span[indices]
        distance = length[indices] * width
        initial = reference[indices]
        if not variable:
            delta = eval_strain_delta(plan, rows, start, params, q, traversal.END)
            return (initial + delta) * distance[:, None]
        left = initial + eval_strain_delta(
            plan, rows, start + width * (0.5 - 3**0.5 / 6), params, q, traversal.LEFT
        )
        right = initial + eval_strain_delta(
            plan, rows, start + width * (0.5 + 3**0.5 / 6), params, q, traversal.RIGHT
        )
        return increment(distance, left, right)

    if plan.motion_groups is not None:
        return tuple(
            integrate(group.indices, group.variable)
            for group in plan.motion_groups.strain
        ), valid

    result = jnp.zeros_like(reference)
    for variable in (False, True):
        indices = np.flatnonzero(
            (plan.steps[:, traversal.KIND] == traversal.BACKBONE)
            & (plan.steps[:, traversal.IS_VARIABLE_STRAIN] == variable)
        )
        if len(indices):
            result = result.at[indices].set(integrate(indices, variable))
    return (result,), valid
