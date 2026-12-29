"""Scalar joint motions in joint coordinates."""

import jax.numpy as jnp
from jax import Array

from ...mechanics import traversal


def eval_joint_motion(
    steps: Array, params: Array, q: Array, *, has_screws: bool
) -> Array:
    """Evaluate scalar joint exponential coordinates.

    Args:
        steps: Traversal rows.
        params: Packed physical fields.
        q: Configuration in traversal order.
        has_screws: Whether any motion needs a pitch parameter.

    Returns:
        Angular and linear exponential coordinates of the increments.
    """
    field = steps[:, traversal.FIELD, None].astype(int)
    axis = params[field + jnp.arange(3)]
    value = jnp.append(q, 0.0)[steps[:, traversal.START].astype(int)]
    vector = axis * value[:, None]
    kind = steps[:, traversal.KIND, None]
    angular = jnp.where(kind == traversal.REVOLUTE, vector, 0.0)
    linear = jnp.where(kind == traversal.PRISMATIC, vector, 0.0)
    if has_screws:
        is_screw = kind == traversal.SCREW
        # Only screw rows have a fourth field. Keep all gather indices valid.
        pitch = params[field + jnp.where(is_screw, 3, 0)]
        angular = jnp.where(is_screw, vector, angular)
        linear = jnp.where(is_screw, vector * pitch, linear)
    return jnp.concatenate((angular, linear), axis=1)
