"""Evaluate attached frames and their velocity maps with shared Lie group operations."""

import jax
import jax.numpy as jnp
from jax import Array

from ...mechanics import serial
from ..math.lie_algebra import se3
from .joints import eval_joint_motion
from .links import eval_link_motion


def eval_frame_motion(
    plan: serial.Traversal, params: Array, q: Array, coordinates: Array
) -> tuple[Array, Array]:
    """Compose relative increments in parent order.

    Args:
        plan: Resolved steps and target indices.
        params: Physical fields in one world.
        q: One configuration.
        coordinates: Endpoints for the world.

    Returns:
        Homogeneous poses in site order and a scalar validity flag.
    """
    steps = jnp.asarray(plan.steps, dtype=q.dtype)
    fixed = steps[:, serial.POSE :].reshape(-1, 4, 4)
    joint = eval_joint_motion(steps, params, q)
    link, valid = eval_link_motion(plan, steps, params, q, coordinates)
    increments = fixed @ jax.vmap(se3.exp)(joint + link)
    parents = steps[:, serial.PARENT].astype(int)

    def compose(index: int, poses: Array) -> Array:
        """Propagate an increment from its parent.

        Args:
            index: Current node.
            poses: World poses computed so far.

        Returns:
            Pose table with one more resolved entry.
        """
        return poses.at[index].set(poses[parents[index]] @ increments[index])

    poses = jax.lax.fori_loop(1, steps.shape[0], compose, increments)
    return poses[jnp.asarray(plan.targets)], valid


def point_jacobians(poses: Array, derivatives: Array) -> Array:
    """Convert matrix derivatives to point velocity columns.

    Args:
        poses: World poses at selected sites.
        derivatives: Configuration derivatives with coordinate axis last.

    Returns:
        World angular and point velocity columns of shape (sites, 6, nv).
    """
    spin = jnp.einsum("sikn,sjk->sijn", derivatives[:, :3, :3], poses[:, :3, :3])
    angular = spin[:, [2, 0, 1], [1, 2, 0], :]
    return jnp.concatenate((angular, derivatives[:, :3, 3]), axis=1)


def sample_frames(
    plan: serial.Traversal, params: Array, q: Array, coordinates: Array, jacobian: bool
) -> tuple[Array, Array]:
    """Evaluate one world of the kinematic query.

    Args:
        plan: Shared traversal.
        params: Physical values.
        q: Configuration.
        coordinates: Frame coordinates.
        jacobian: Request velocity maps instead of poses.

    Returns:
        Frames with original sample axes and a domain flag.
    """

    def poses(configuration: Array) -> tuple[Array, tuple[Array, Array]]:
        """Retain the primal pose for the velocity map.

        Args:
            configuration: Differentiable coordinates.

        Returns:
            Pose values with auxiliary transforms and validity.
        """
        result = eval_frame_motion(plan, params, configuration, coordinates)
        return result[0], result

    if jacobian:
        derivatives, (values, valid) = jax.jacfwd(poses, has_aux=True)(q)
        values = point_jacobians(values, derivatives)
    else:
        values, valid = eval_frame_motion(plan, params, q, coordinates)
    return values.reshape((*plan.sample_shape, *values.shape[1:])), valid
