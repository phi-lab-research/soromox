"""Evaluate attached frames and their velocity maps with shared Lie group operations."""

import jax
import jax.numpy as jnp
from jax import Array

from ...mechanics import traversal
from ..math.lie_algebra import se2, se3
from ..math.rotations import quaternion_to_rotation_matrix
from .configuration import configuration_rate_matrix
from .joints import eval_joint_motion, eval_screw_motion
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
    motion_traversal: traversal.Traversal,
    packed_params: Array,
    q: Array,
    reference_abscissas: Array,
) -> tuple[Array, Array]:
    """Evaluate independent local increments before traversing the tree.

    Args:
        motion_traversal: Resolved steps and target indices.
        packed_params: Physical fields in one world.
        q: One configuration.
        reference_abscissas: Endpoints for the world.

    Returns:
        Parent relative poses in traversal order and a scalar validity flag.
    """
    steps = jnp.asarray(motion_traversal.steps, dtype=q.dtype)
    fixed = steps[:, traversal.POSE : traversal.COEFFICIENT_START].reshape(-1, 4, 4)
    uses_quaternion_base = q.shape[0] != len(motion_traversal.strain_basis.components)
    values = q[1:] if uses_quaternion_base else q
    links, valid = eval_link_motion(
        motion_traversal, steps, packed_params, values, reference_abscissas
    )
    groups = motion_traversal.motion_groups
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
    # Only screws read pitch. Apply the exponential once across all scalar motions.
    motions = []
    if len(groups.joints):
        motions.append(eval_joint_motion(steps[groups.joints], packed_params, values))
    if len(groups.screws):
        motions.append(eval_screw_motion(steps[groups.screws], packed_params, values))
    if motions:
        parts.append(jax.vmap(se3.exp)(jnp.concatenate(motions)))
    increments = jnp.concatenate(parts)[groups.order]
    for i in range(1, min(len(motion_traversal.steps), 3)):
        kind = motion_traversal.steps[i, traversal.KIND]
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
    motion_traversal: traversal.Traversal,
    packed_params: Array,
    q: Array,
    reference_abscissas: Array,
) -> tuple[Array, Array]:
    """Compose relative increments in parent order.

    Args:
        motion_traversal: Resolved steps and target indices.
        packed_params: Physical fields in one world.
        q: One configuration.
        reference_abscissas: Endpoints for the world.

    Returns:
        Homogeneous poses in traversal order and a scalar validity flag.
    """
    increments, valid = eval_relative_motion(
        motion_traversal, packed_params, q, reference_abscissas
    )
    parents = jnp.asarray(motion_traversal.steps[:, traversal.PARENT], dtype=int)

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
    motion_traversal: traversal.Traversal,
    packed_params: Array,
    q: Array,
    reference_abscissas: Array,
) -> tuple[Array, Array]:
    """Select the requested frames from the tree traversal.

    Args:
        motion_traversal: Resolved steps and target indices.
        packed_params: Physical fields in one world.
        q: One configuration.
        reference_abscissas: Reference abscissas in this world.

    Returns:
        Homogeneous poses in site order and a scalar validity flag.
    """
    poses, valid = eval_node_motion(
        motion_traversal, packed_params, q, reference_abscissas
    )
    return poses[jnp.asarray(motion_traversal.targets)], valid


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
    motion_traversal: traversal.Traversal,
    packed_params: Array,
    q: Array,
    reference_abscissas: Array,
    jacobian: bool,
) -> tuple[Array, Array | None, Array]:
    """Evaluate one world of the kinematic query.

    Args:
        motion_traversal: Shared traversal.
        packed_params: Physical values.
        q: Configuration.
        reference_abscissas: Frame coordinates.
        jacobian: Include velocity maps for the sampled poses.

    Returns:
        Poses, optional Jacobians with the original sample axes and a domain flag.
    """

    def poses(configuration: Array) -> tuple[Array, tuple[Array, Array]]:
        """Retain the primal pose for the velocity map.

        Args:
            configuration: Differentiable coordinates.

        Returns:
            Pose values with auxiliary transforms and validity.
        """
        result = eval_frame_motion(
            motion_traversal, packed_params, configuration, reference_abscissas
        )
        return result[0], result

    if jacobian:
        derivatives, (values, valid) = jax.jacfwd(poses, has_aux=True)(q)
        columns = point_jacobians(values, derivatives)
        if q.shape[0] != len(motion_traversal.strain_basis.components):
            columns = columns @ configuration_rate_matrix(q)
        columns = columns.reshape((*motion_traversal.sample_shape, *columns.shape[1:]))
    else:
        columns = None
        values, valid = eval_frame_motion(
            motion_traversal, packed_params, q, reference_abscissas
        )
    return (
        values.reshape((*motion_traversal.sample_shape, *values.shape[1:])),
        columns,
        valid,
    )
