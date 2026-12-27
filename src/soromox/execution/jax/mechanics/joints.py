"""Scalar joint motions in joint coordinates."""

import jax.numpy as jnp
from jax import Array

from ...mechanics import traversal


def eval_joint_motion(steps: Array, params: Array, q: Array) -> Array:
    """Evaluate scalar joint exponential coordinates.

    Args:
        steps: Traversal rows.
        params: Packed physical fields.
        q: Configuration in traversal order.

    Returns:
        Revolute and prismatic increments with zero rows for fixed motion.
    """
    axis = params[steps[:, traversal.FIELD, None].astype(int) + jnp.arange(3)]
    value = jnp.append(q, 0.0)[steps[:, traversal.START].astype(int)]
    vector = axis * value[:, None]
    kind = steps[:, traversal.KIND, None]
    return jnp.concatenate(
        (
            jnp.where(kind == traversal.REVOLUTE, vector, 0.0),
            jnp.where(kind == traversal.PRISMATIC, vector, 0.0),
        ),
        axis=1,
    )
