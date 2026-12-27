"""Scalar joint motions in joint coordinates."""

import jax.numpy as jnp
from jax import Array

from ...mechanics import serial as s


def eval_joint_motion(steps: Array, params: Array, q: Array) -> Array:
    """Evaluate scalar joint exponential coordinates.

    Args:
        steps: Traversal rows.
        params: Packed physical fields.
        q: Configuration in traversal order.

    Returns:
        Revolute and prismatic increments with zero rows for fixed motion.
    """
    axis = params[steps[:, s.FIELD, None].astype(int) + jnp.arange(3)]
    value = jnp.append(q, 0.0)[steps[:, s.START].astype(int)]
    vector = axis * value[:, None]
    kind = steps[:, s.KIND, None]
    return jnp.concatenate(
        (
            jnp.where(kind == s.REVOLUTE, vector, 0.0),
            jnp.where(kind == s.PRISMATIC, vector, 0.0),
        ),
        axis=1,
    )
