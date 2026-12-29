"""Evaluate strain at material frames."""

import jax.numpy as jnp
from jax import Array

from ..operands import map_worlds


def sample_strain(
    weights: Array, material_coordinates: Array, reference: Array, num_worlds: int
) -> tuple[Array, Array]:
    """Evaluate the reference field and strain increment on a material grid.

    Args:
        weights: Shared or per-world basis rows in material axes.
        material_coordinates: Generalized coordinates of the selected link.
        reference: Intrinsic angular and translational strain.
        num_worlds: Rows in this model group.

    Returns:
        Strain of shape (W, *samples, 6) and a validity flag per world.
    """
    value = map_worlds(
        lambda basis, q, ref: basis @ q + ref,
        num_worlds,
        weights,
        material_coordinates,
        reference,
    )
    valid = jnp.isfinite(value.reshape(num_worlds, -1)).all(axis=1)
    return value, valid
