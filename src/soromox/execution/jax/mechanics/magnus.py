"""Spatial increments for a right multiplied body strain."""

import jax.numpy as jnp
from jax import Array

from ..math.lie_algebra import se2, se3


def increment(length: Array, left: Array, right: Array) -> Array:
    """Apply the fourth order two point Magnus rule.

    Args:
        length: Physical step lengths in meters.
        left: First Gauss strain per interval.
        right: Second Gauss strain per interval.

    Returns:
        Exponential coordinates of each relative pose.
    """
    algebra = se2 if left.shape[1] == 3 else se3
    h = length[:, None]
    return h * (left + right) / 2 + (3**0.5 / 12) * h * h * algebra.bracket(left, right)


def increment_rates(
    length: Array,
    left: Array,
    right: Array,
    left_rates: Array,
    right_rates: Array,
    *,
    compute_bias: bool,
    compute_mixed_bias: bool = False,
) -> tuple[Array, Array]:
    """Apply the bilinear product rule to the Magnus commutator.

    Args:
        length: Clipped interval lengths.
        left: First Gauss strains.
        right: Second Gauss strains.
        left_rates: First Gauss strain columns with optional velocity last.
        right_rates: Second Gauss strain columns in the same order.
        compute_bias: Compute the quadratic term along the last column.
        compute_mixed_bias: Pair every direction with the physical velocity.

    Returns:
        Increment columns and second time derivative at constant velocity.
    """
    algebra = se2 if left.shape[1] == 3 else se3
    h = length[:, None, None]
    factor = 3**0.5 / 12 * h * h
    columns = h * (left_rates + right_rates) / 2 + factor * (
        algebra.bracket(left_rates, right[..., None])
        + algebra.bracket(left[..., None], right_rates)
    )
    if compute_mixed_bias:
        # Half the velocity derivative of the quadratic bracket term.
        return columns, factor * (
            algebra.bracket(left_rates[..., :-1], right_rates[..., -1:])
            + algebra.bracket(left_rates[..., -1:], right_rates[..., :-1])
        )
    bias = (
        2 * factor[..., 0] * algebra.bracket(left_rates[..., -1], right_rates[..., -1])
        if compute_bias
        else jnp.zeros_like(left)
    )
    return columns, bias
