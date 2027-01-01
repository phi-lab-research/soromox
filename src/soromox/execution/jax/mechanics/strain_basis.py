"""Sampled and polynomial fields in cell coordinates."""

import jax.numpy as jnp
import numpy as np
from jax import Array

from ...mechanics import traversal


def eval_strain_basis(
    motion_traversal: traversal.Traversal,
    steps: Array,
    fraction: Array,
    packed_params: Array,
    slot: int = traversal.END,
) -> Array:
    """Evaluate the sparse strain map in each integration interval.

    Args:
        motion_traversal: Static coefficient ordering.
        steps: Traversal rows.
        fraction: Normalized abscissa per step.
        packed_params: Editable physical fields including reference lengths.
        slot: Left or right integration sample, or the material endpoint.

    Returns:
        Array of shape (steps, 6, nv) in angular then linear order.
    """
    columns = jnp.arange(len(motion_traversal.strain_basis.components))
    components = jnp.asarray(motion_traversal.strain_basis.components)
    values = _mode_values(
        motion_traversal, steps, fraction, packed_params, slot, columns, components
    )
    mask = (columns >= steps[:, traversal.START, None]) & (
        columns < steps[:, traversal.STOP, None]
    )
    axes = jnp.arange(6)[:, None] == components
    return jnp.where(mask[:, None, :] & axes, values[:, None, :], 0.0)


def eval_strain_delta(
    motion_traversal: traversal.Traversal,
    rows: np.ndarray,
    fraction: Array,
    packed_params: Array,
    q: Array,
    slot: int,
    *,
    local_columns: np.ndarray | None = None,
) -> Array:
    """Apply active strain modes to one configuration or a batch of directions.

    Args:
        motion_traversal: Static basis tables.
        rows: Backbone intervals in sampling order.
        fraction: Normalized coordinates within the links.
        packed_params: Physical parameters of this world.
        q: Coordinates (nv,) or compressed directions (nv, columns).
        slot: Sampling location within the integration interval.
        local_columns: Static index of the unit direction in each row of a
            canonical direction matrix. Omit for general direction matrices.

    Returns:
        Six strain variations per interval, retaining any trailing direction axis.
    """
    starts = rows[:, traversal.START].astype(int)
    widths = rows[:, traversal.STOP].astype(int) - starts
    width = int(widths.max())
    if not width:
        return jnp.zeros((len(rows), 6, *q.shape[1:]), dtype=q.dtype)
    active = np.arange(width) < widths[:, None]
    columns = np.where(active, starts[:, None] + np.arange(width), 0)
    components = np.where(active, motion_traversal.strain_basis.components[columns], -1)
    weights = _mode_values(
        motion_traversal,
        jnp.asarray(rows, dtype=q.dtype),
        fraction,
        packed_params,
        slot,
        columns,
        components,
    )
    if q.ndim == 2:
        # Contract local basis columns directly. No interval needs a map
        # with one column for every coordinate in the entire mechanism.
        axes = np.arange(6)[:, None] == components[:, None, :]
        basis = jnp.where(axes, weights[:, None, :], 0.0)
        # With full blocks in local order the gathered direction matrix
        # is the identity at every sample. Check only static layout data.
        if (
            local_columns is not None
            and width == q.shape[1]
            and np.all(active)
            and np.all(local_columns[columns] == np.arange(width))
        ):
            return basis
        return basis @ q[columns]
    values = weights * q[columns]
    if np.all(components == components[:1]):
        # Homogeneous cells have the same compact component slices at every site.
        zero = jnp.zeros_like(fraction)
        return jnp.stack(
            [
                values[:, np.flatnonzero(components[0] == axis)].sum(axis=1)
                if axis in components[0]
                else zero
                for axis in range(6)
            ],
            axis=1,
        )
    selector = np.arange(6)[:, None] == components[:, None, :]
    return jnp.sum(jnp.where(selector, values[:, None, :], 0), axis=-1)


def _mode_values(
    motion_traversal: traversal.Traversal,
    steps: Array,
    fraction: Array,
    packed_params: Array,
    slot: int,
    columns: Array | np.ndarray,
    components: Array | np.ndarray,
) -> Array:
    """Evaluate scalar modes for a dense or interval-local column map.

    Args:
        motion_traversal: Packed polynomial and sampled basis tables.
        steps: Selected motion increments.
        fraction: Normalized coordinate of each sample.
        packed_params: Packed physical fields.
        slot: Left, right or endpoint sample.
        columns: Shared indices or one row of local indices per step.
        components: Strain component corresponding to each index.

    Returns:
        One scalar coefficient per sample and requested column.
    """
    x = 2 * (fraction * steps[:, traversal.CELLS] - steps[:, traversal.CELL]) - 1
    degrees = (columns - steps[:, traversal.START, None].astype(int)) % (
        1 + steps[:, traversal.DEGREE, None].astype(int)
    )
    values = jnp.ones_like(degrees, dtype=x.dtype)
    prev = jnp.ones_like(x)
    polynomials = [prev]
    cur = x
    max_degree = int(motion_traversal.steps[:, traversal.DEGREE].max())
    for k in range(1, max_degree + 1):
        polynomials.append(cur)
        values = jnp.where(degrees == k, cur[:, None], values)
        prev, cur = cur, ((2 * k + 1) * x * cur - k * prev) / (k + 1)
    if len(motion_traversal.strain_basis.coefficients):
        base = steps[:, traversal.COEFFICIENT_START, None].astype(int)
        indices = base + columns - steps[:, traversal.START, None].astype(int)
        modes = jnp.asarray(motion_traversal.strain_basis.coefficients, dtype=x.dtype)[
            indices.clip(0, len(motion_traversal.strain_basis.coefficients) - 1)
        ]
        transformed = jnp.einsum(
            "ijk,ik->ij", modes, jnp.stack(polynomials[: modes.shape[-1]], axis=1)
        )
        values = jnp.where(base >= 0, transformed, values)
    if motion_traversal.strain_basis.samples.shape[1]:
        base = steps[:, traversal.SAMPLE_START, None].astype(int)
        indices = base + columns - steps[:, traversal.START, None].astype(int)
        samples = jnp.asarray(
            motion_traversal.strain_basis.samples[0, :, slot], dtype=x.dtype
        )
        values = jnp.where(
            base >= 0, samples[indices.clip(0, len(samples) - 1)], values
        )
    if motion_traversal.steps[:, traversal.NORMALIZE].any():
        length = packed_params[steps[:, traversal.FIELD].astype(int)]
        angular = components < 3
        values = values / jnp.where(
            (steps[:, traversal.NORMALIZE, None] > 0) & angular, length[:, None], 1
        )
    return values
