"""Backbone increments at material sites and integration nodes."""

from collections.abc import Callable
from functools import partial

import jax.numpy as jnp
import numpy as np
from jax import Array

from ...mechanics import traversal
from .magnus import increment, increment_rates
from .strain_basis import eval_strain_delta


def eval_link_motion(
    motion_traversal: traversal.Traversal,
    steps: Array,
    packed_params: Array,
    q: Array,
    reference_abscissas: Array,
    *,
    directions: Array | None = None,
    local_columns: np.ndarray | None = None,
    compute_bias: bool = False,
    compute_mixed_bias: bool = False,
    planar: bool = False,
    metric_intervals: tuple[np.ndarray, Array] | None = None,
) -> tuple[tuple[Array, ...], tuple[Array, ...], tuple[Array, ...], Array]:
    """Clip the last interval to each requested reference coordinate.

    Args:
        motion_traversal: Basis layout.
        steps: Traversal rows.
        packed_params: Packed physical fields.
        q: Configuration.
        reference_abscissas: Endpoints in meters or link fractions.
        directions: Optional compressed velocity columns in coordinate order.
        local_columns: Index of each velocity in the repeated local identity.
            Omit for arbitrary directions. The physical velocity is separate.
        compute_bias: Compute the convective acceleration for the final velocity column.
        compute_mixed_bias: Return mixed acceleration columns for the Coriolis matrix.
        planar: Restrict validated xy strain to angular z and linear xy.
        metric_intervals: Sample rows and their lower bounds after length normalization.

    Returns:
        Increments and optional direction columns and bias per strain group, and
        a scalar validity flag. Constant strain
        integrates over the clipped length. Variable strain uses the two
        Gauss points of the clipped interval.
    """
    field = steps[:, traversal.FIELD].astype(int)
    rod = steps[:, traversal.KIND] == traversal.BACKBONE
    length = jnp.where(rod, packed_params[field], 1.0)
    end = jnp.where(
        steps[:, traversal.IS_ABSOLUTE_ABSCISSA] > 0,
        reference_abscissas / length,
        reference_abscissas,
    )
    valid = jnp.all((length > 0) & (end >= 0) & (end <= 1))
    lo = steps[:, traversal.LOWER]
    if metric_intervals is not None:
        rows, lower = metric_intervals
        lo = lo.at[rows].set(lower)
    span = jnp.clip(end, lo, steps[:, traversal.UPPER]) - lo
    reference = packed_params[field[:, None] + 1 + jnp.arange(6)]
    planar_indices = np.flatnonzero(motion_traversal.steps[:, traversal.IS_PLANAR])
    if len(planar_indices):
        valid &= jnp.all(reference[planar_indices][:, jnp.array([0, 1, 5])] == 0.0)

    components = slice(2, 5) if planar else slice(None)
    increments = []
    columns = []
    biases = []
    for group in motion_traversal.motion_groups.strain:
        indices = group.indices
        rows = motion_traversal.steps[indices]
        start, width = lo[indices], span[indices]
        distance = length[indices] * width
        initial = reference[indices]

        # Share a constant basis across all samples of the same strain cell.
        uniform = (
            not group.variable
            and np.all(rows[:, traversal.START] == rows[0, traversal.START])
            and np.all(rows[:, traversal.STOP] == rows[0, traversal.STOP])
            and np.all(rows[:, traversal.FIELD] == rows[0, traversal.FIELD])
            and not motion_traversal.strain_basis.samples.shape[1]
        )
        if uniform:
            rows = rows[:1]
            start = start[:1]
        # Variable strain evaluates two basis samples per Magnus increment.
        # Keep the shared constant strain contraction intact. Removing its
        # product slows dense planar rollouts on CPU.
        strain = partial(
            eval_strain_delta,
            motion_traversal,
            rows,
            packed_params=packed_params,
            local_columns=local_columns if group.variable else None,
        )

        if not group.variable:
            delta = strain(start, q=q, slot=traversal.END)
            increments.append((initial + delta)[:, components] * distance[:, None])
            if directions is not None:
                columns.append(
                    _strain_rates(
                        strain, directions, compute_bias, start, traversal.END
                    )[:, components]
                    * distance[:, None, None]
                )
                biases.append(
                    jnp.zeros_like(
                        columns[-1][..., :-1]
                        if compute_mixed_bias
                        else initial[:, components]
                    )
                )
            continue
        first = start + width * (0.5 - 3**0.5 / 6)
        second = start + width * (0.5 + 3**0.5 / 6)
        left = initial + strain(first, q=q, slot=traversal.LEFT)
        right = initial + strain(second, q=q, slot=traversal.RIGHT)
        left, right = left[:, components], right[:, components]
        increments.append(increment(distance, left, right))
        if directions is not None:
            # Keep basis columns shared under vmap. Preserve the fused FP32
            # evaluation order for cancellation-sensitive velocity terms.
            separate = (
                compute_bias
                and not compute_mixed_bias
                and directions.shape[1] > 1
                and directions.dtype == jnp.float64
            )
            if separate:
                basis_rates, _ = increment_rates(
                    distance,
                    left,
                    right,
                    strain(first, q=directions[:, :-1], slot=traversal.LEFT)[
                        :, components
                    ],
                    strain(second, q=directions[:, :-1], slot=traversal.RIGHT)[
                        :, components
                    ],
                    compute_bias=False,
                )
            inputs = directions[:, -1:] if separate else directions
            rates, bias = increment_rates(
                distance,
                left,
                right,
                _strain_rates(strain, inputs, compute_bias, first, traversal.LEFT)[
                    :, components
                ],
                _strain_rates(strain, inputs, compute_bias, second, traversal.RIGHT)[
                    :, components
                ],
                compute_bias=compute_bias,
                compute_mixed_bias=compute_mixed_bias,
            )
            if separate:
                rates = jnp.concatenate((basis_rates, rates), axis=2)
            columns.append(rates)
            biases.append(bias)
    return tuple(increments), tuple(columns), tuple(biases), valid


def _strain_rates(
    strain: Callable[..., Array],
    directions: Array,
    compute_bias: bool,
    fraction: Array,
    slot: int,
) -> Array:
    """Keep constant direction columns independent of the current speed.

    Args:
        strain: Bound strain evaluation for this group.
        directions: Column inputs with optional velocity last.
        compute_bias: Whether a velocity column is present.
        fraction: Normalized sample abscissas.
        slot: Basis sample selector.

    Returns:
        Strain columns with optional physical rate last.
    """
    if not compute_bias:
        return strain(fraction, q=directions, slot=slot)
    velocity = strain(fraction, q=directions[:, -1], slot=slot)
    if directions.shape[1] == 1:
        return velocity[..., None]
    return jnp.concatenate(
        (
            strain(fraction, q=directions[:, :-1], slot=slot),
            velocity[..., None],
        ),
        axis=2,
    )
