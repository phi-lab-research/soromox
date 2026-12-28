"""Sampled and polynomial fields in cell coordinates."""

import jax.numpy as jnp
from jax import Array

from ...mechanics import traversal


def eval_strain_basis(
    plan: traversal.Traversal,
    steps: Array,
    fraction: Array,
    params: Array,
    slot: int = traversal.END,
) -> Array:
    """Evaluate the sparse strain map in each integration interval.

    Args:
        plan: Static coefficient ordering.
        steps: Traversal rows.
        fraction: Normalized abscissa per step.
        params: Editable physical fields including reference lengths.
        slot: Left or right integration sample, or the material endpoint.

    Returns:
        Array of shape (steps, 6, nv) in angular then linear order.
    """
    x = 2 * (fraction * steps[:, traversal.CELLS] - steps[:, traversal.CELL]) - 1
    columns = jnp.arange(len(plan.strain_basis.components))
    degrees = (columns - steps[:, traversal.START, None].astype(int)) % (
        1 + steps[:, traversal.DEGREE, None].astype(int)
    )
    values = jnp.ones_like(degrees, dtype=x.dtype)
    prev = jnp.ones_like(x)
    polynomials = [prev]
    cur = x
    max_degree = int(plan.steps[:, traversal.DEGREE].max())
    for k in range(1, max_degree + 1):
        polynomials.append(cur)
        values = jnp.where(degrees == k, cur[:, None], values)
        prev, cur = cur, ((2 * k + 1) * x * cur - k * prev) / (k + 1)
    if len(plan.strain_basis.coefficients):
        base = steps[:, traversal.COEFFICIENT_START, None].astype(int)
        indices = base + columns - steps[:, traversal.START, None].astype(int)
        modes = jnp.asarray(plan.strain_basis.coefficients, dtype=x.dtype)[
            indices.clip(0, len(plan.strain_basis.coefficients) - 1)
        ]
        transformed = jnp.einsum(
            "ijk,ik->ij", modes, jnp.stack(polynomials[: modes.shape[-1]], axis=1)
        )
        values = jnp.where(base >= 0, transformed, values)
    if plan.strain_basis.samples.shape[1]:
        base = steps[:, traversal.SAMPLE_START, None].astype(int)
        indices = base + columns - steps[:, traversal.START, None].astype(int)
        samples = jnp.asarray(plan.strain_basis.samples[0, :, slot], dtype=x.dtype)
        values = jnp.where(
            base >= 0, samples[indices.clip(0, len(samples) - 1)], values
        )
    if plan.steps[:, traversal.NORMALIZE].any():
        length = params[steps[:, traversal.FIELD].astype(int)]
        angular = jnp.asarray(plan.strain_basis.components) < 3
        values = values / jnp.where(
            (steps[:, traversal.NORMALIZE, None] > 0) & angular, length[:, None], 1
        )
    mask = (columns >= steps[:, traversal.START, None]) & (
        columns < steps[:, traversal.STOP, None]
    )
    axes = jnp.arange(6)[:, None] == jnp.asarray(plan.strain_basis.components)
    return jnp.where(mask[:, None, :] & axes, values[:, None, :], 0.0)
