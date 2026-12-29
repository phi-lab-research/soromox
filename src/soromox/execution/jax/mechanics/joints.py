"""Scalar joint motions in joint coordinates."""

import jax.numpy as jnp
from jax import Array

from ...mechanics import traversal


def _axis_displacement(steps: Array, params: Array, q: Array) -> Array:
    """Scale each motion axis by the corresponding position.

    Args:
        steps: Rows of scalar joint increments.
        params: Packed physical fields in one world.
        q: Positions aligned with velocity indices.

    Returns:
        One three-component displacement per motion.
    """
    field = steps[:, traversal.FIELD, None].astype(int)
    axis = params[field + jnp.arange(3)]
    value = jnp.append(q, 0.0)[steps[:, traversal.START].astype(int)]
    return axis * value[:, None]


def eval_joint_motion(steps: Array, params: Array, q: Array) -> Array:
    """Evaluate revolute and prismatic increments.

    Args:
        steps: Revolute and prismatic traversal rows.
        params: Packed physical fields in one world.
        q: Positions aligned with velocity indices.

    Returns:
        Angular and linear exponential coordinates of each increment.
    """
    vector = _axis_displacement(steps, params, q)
    kind = steps[:, traversal.KIND, None]
    angular = jnp.where(kind == traversal.REVOLUTE, vector, 0.0)
    linear = jnp.where(kind == traversal.PRISMATIC, vector, 0.0)
    return jnp.concatenate((angular, linear), axis=1)


def eval_screw_motion(steps: Array, params: Array, q: Array) -> Array:
    """Evaluate rotation and translation along each screw axis.

    Args:
        steps: Screw traversal rows.
        params: Packed physical fields with signed pitch in meters per radian.
        q: Positions aligned with velocity indices.

    Returns:
        Angular and linear exponential coordinates of each increment.
    """
    angular = _axis_displacement(steps, params, q)
    pitch = params[steps[:, traversal.FIELD, None].astype(int) + 3]
    return jnp.concatenate((angular, angular * pitch), axis=1)
