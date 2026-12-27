"""Legendre fields in cell coordinates."""

import jax.numpy as jnp
from jax import Array

from ...mechanics import traversal
from ..operands import map_worlds


def basis(plan: traversal.Traversal, steps: Array, fraction: Array) -> Array:
    """Evaluate the sparse strain map in each integration interval.

    Args:
        plan: Static coefficient ordering.
        steps: Traversal rows.
        fraction: Normalized abscissa per step.

    Returns:
        Array of shape (steps, 6, nv) in angular then linear order.
    """
    x = 2 * (fraction * steps[:, traversal.CELLS] - steps[:, traversal.CELL]) - 1
    columns = jnp.arange(len(plan.components))
    degrees = (columns - steps[:, traversal.START, None].astype(int)) % (
        1 + steps[:, traversal.DEGREE, None].astype(int)
    )
    values = jnp.ones_like(degrees, dtype=x.dtype)
    prev = jnp.ones_like(x)
    cur = x
    for k in range(1, plan.max_degree + 1):
        values = jnp.where(degrees == k, cur[:, None], values)
        prev, cur = cur, ((2 * k + 1) * x * cur - k * prev) / (k + 1)
    mask = (columns >= steps[:, traversal.START, None]) & (
        columns < steps[:, traversal.STOP, None]
    )
    axes = jnp.arange(6)[:, None] == jnp.asarray(plan.components)
    return jnp.where(mask[:, None, :] & axes, values[:, None, :], 0.0)


def sample_strain(
    weights: Array, coordinates: Array, reference: Array, num_worlds: int
) -> tuple[Array, Array]:
    """Evaluate the reference field and strain increment on a material grid.

    Args:
        weights: Shared or per-world basis rows in material axes.
        coordinates: Generalized coordinates of the selected link.
        reference: Intrinsic angular and translational strain.
        num_worlds: Rows in this model group.

    Returns:
        Strain of shape (W, *samples, 6) and a validity flag per world.
    """
    value = map_worlds(
        lambda basis, q, ref: basis @ q + ref,
        num_worlds,
        weights,
        coordinates,
        reference,
    )
    valid = jnp.isfinite(value.reshape(num_worlds, -1)).all(axis=1)
    return value, valid
