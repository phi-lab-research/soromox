"""Evaluate attached frames and their velocity maps with shared Lie group operations."""

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ...mechanics import traversal
from ..math.lie_algebra import se2, se3
from ..math.rotations import quaternion_to_rotation_matrix
from .configuration import configuration_rate_matrix
from .joints import eval_joint_motion
from .links import eval_link_motion


def _planar_increments(xi: Array) -> tuple[Array, Array]:
    """Exponentiate planar strains and check the omitted components.

    Args:
        xi: Six exponential coordinates per backbone interval.

    Returns:
        Embedded poses and a flag indicating that all motions lie in the xy plane.
    """
    valid = jnp.all(xi[:, jnp.array([0, 1, 5])] == 0.0)
    return jax.vmap(se2.exp)(xi[:, 2:5]), valid


def eval_relative_motion(
    plan: traversal.Traversal, params: Array, q: Array, coordinates: Array
) -> tuple[Array, Array]:
    """Evaluate independent local increments before traversing the tree.

    Args:
        plan: Resolved steps and target indices.
        params: Physical fields in one world.
        q: One configuration.
        coordinates: Endpoints for the world.

    Returns:
        Parent relative poses in traversal order and a scalar validity flag.
    """
    steps = jnp.asarray(plan.steps, dtype=q.dtype)
    fixed = steps[:, traversal.POSE : traversal.COEFFICIENT_START].reshape(-1, 4, 4)
    free = q.shape[0] != len(plan.strain_basis.components)
    values = q[1:] if free else q
    links, valid = eval_link_motion(plan, steps, params, values, coordinates)
    groups = plan.motion_groups
    if groups is not None:
        # Keep the local exponentials compact through differentiation. Only
        # the final poses need to be in parent order for tree propagation.
        parts = [fixed[groups.fixed]]
        for group, xi in zip(groups.strain, links, strict=True):
            if group.planar:
                poses, planar_valid = _planar_increments(xi)
                valid &= planar_valid
                parts.append(poses)
            else:
                parts.append(jax.vmap(se3.exp)(xi))
        if len(groups.joints):
            joint = eval_joint_motion(steps[groups.joints], params, values)
            parts.append(jax.vmap(se3.exp)(joint))
        increments = jnp.concatenate(parts)[groups.order]
    else:
        xi = eval_joint_motion(steps, params, values) + links[0]
        planar_indices = np.flatnonzero(plan.steps[:, traversal.IS_PLANAR])
        spatial_indices = np.flatnonzero(
            (plan.steps[:, traversal.IS_PLANAR] == 0)
            & np.isin(
                plan.steps[:, traversal.KIND],
                (traversal.PRISMATIC, traversal.REVOLUTE, traversal.BACKBONE),
            )
        )
        increments = fixed
        if len(spatial_indices):
            increments = increments.at[spatial_indices].set(
                jax.vmap(se3.exp)(xi[spatial_indices])
            )
        if len(planar_indices):
            poses, planar_valid = _planar_increments(xi[planar_indices])
            valid &= planar_valid
            increments = increments.at[planar_indices].set(poses)
    for i in range(1, min(len(plan.steps), 3)):
        kind = plan.steps[i, traversal.KIND]
        if kind == traversal.FREE:
            valid &= jnp.linalg.norm(q[:4]) > 0
            increments = (
                increments.at[i, :3, :3]
                .set(quaternion_to_rotation_matrix(q[:4]))
                .at[i, :3, 3]
                .set(q[4:7])
            )
        if kind == traversal.PLANAR:
            increments = increments.at[i].set(se2.pose(q[0], q[1], q[2]))
    return increments, valid


def eval_node_motion(
    plan: traversal.Traversal, params: Array, q: Array, coordinates: Array
) -> tuple[Array, Array]:
    """Compose relative increments in parent order.

    Args:
        plan: Resolved steps and target indices.
        params: Physical fields in one world.
        q: One configuration.
        coordinates: Endpoints for the world.

    Returns:
        Homogeneous poses in traversal order and a scalar validity flag.
    """
    increments, valid = eval_relative_motion(plan, params, q, coordinates)
    parents = jnp.asarray(plan.steps[:, traversal.PARENT], dtype=int)

    def compose(index: int, poses: Array) -> Array:
        """Propagate an increment from its parent.

        Args:
            index: Current node.
            poses: World poses computed so far.

        Returns:
            Pose table with one more resolved entry.
        """
        return poses.at[index].set(poses[parents[index]] @ increments[index])

    poses = jax.lax.fori_loop(1, increments.shape[0], compose, increments)
    return poses, valid


def eval_frame_motion(
    plan: traversal.Traversal, params: Array, q: Array, coordinates: Array
) -> tuple[Array, Array]:
    """Select the requested frames from the tree traversal.

    Args:
        plan: Resolved steps and target indices.
        params: Physical fields in one world.
        q: One configuration.
        coordinates: Material coordinates in this world.

    Returns:
        Homogeneous poses in site order and a scalar validity flag.
    """
    poses, valid = eval_node_motion(plan, params, q, coordinates)
    return poses[jnp.asarray(plan.targets)], valid


def point_jacobians(poses: Array, derivatives: Array) -> Array:
    """Convert matrix derivatives to point velocity columns.

    Args:
        poses: World poses at selected sites.
        derivatives: Configuration derivatives with coordinate axis last.

    Returns:
        World angular and point velocity columns of shape (sites, 6, nv).
    """
    # Only the three off-diagonal entries of each skew matrix are needed.
    angular = jnp.sum(
        derivatives[:, [2, 0, 1], :3, :] * poses[:, [1, 2, 0], :3, None],
        axis=2,
    )
    return jnp.concatenate((angular, derivatives[:, :3, 3]), axis=1)


def sample_frames(
    plan: traversal.Traversal,
    params: Array,
    q: Array,
    coordinates: Array,
    jacobian: bool,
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
        if q.shape[0] != len(plan.strain_basis.components):
            values = values @ configuration_rate_matrix(q)
    else:
        values, valid = eval_frame_motion(plan, params, q, coordinates)
    return values.reshape((*plan.sample_shape, *values.shape[1:])), valid
