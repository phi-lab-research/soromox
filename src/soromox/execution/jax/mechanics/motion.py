"""Transport local pose variations, velocities and bias accelerations in one tree traversal."""

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ...mechanics import traversal
from ...mechanics.scheduling import LevelSchedule
from ..math.lie_algebra.so3 import skew, vee
from ..math.linear_algebra import small_matrix_product
from .configuration import configuration_rate_matrix
from .kinematics import eval_relative_motion, point_jacobians


def _compose(parent: Array, local: Array) -> Array:
    """Apply the first and second product rules to a moving attachment.

    Args:
        parent: World transform followed by compressed pose variations,
            the time derivative and the second derivative at zero acceleration.
        local: Relative transforms and derivatives in the same order.

    Returns:
        World transform and derivatives for the child frame.
    """
    pose = small_matrix_product(parent[0], local[0])
    variations = small_matrix_product(parent[0], local[1:]) + small_matrix_product(
        parent[1:], local[0]
    )
    pose_ddot = variations[-1] + 2 * small_matrix_product(parent[-2], local[-2])
    return jnp.concatenate((pose[None], variations[:-1], pose_ddot[None]))


def _traverse(motion_traversal: traversal.Traversal, local: Array) -> Array:
    """Compose internal frames in order and evaluate terminal samples together.

    Args:
        motion_traversal: Static parent indices, with the world at node zero.
        local: Local transforms, variations and time derivatives per node.

    Returns:
        World motion in traversal order, including every mass sample.
    """
    parents = motion_traversal.steps[:, traversal.PARENT].astype(np.int32)
    internal, indices = np.unique(parents, return_inverse=True)
    if len(internal) == 1:
        return local
    incoming = indices[internal]
    if np.array_equal(incoming[1:], np.arange(len(internal) - 1)):
        # A serial scan needs neither a batch dimension nor a parent gather.
        def advance(parent: Array, child: Array) -> tuple[Array, Array]:
            """Compose a single child along the chain.

            Args:
                parent: Motion of the preceding node.
                child: Relative motion of the next node.

            Returns:
                World motion as the carry and output of this step.
            """
            result = _compose(parent, child)
            return result, result

        _, chain = jax.lax.scan(advance, local[0], local[internal[1:]])
        nodes = jnp.concatenate((local[:1], chain))
    else:
        nodes = _compose_levels(incoming, internal, local)
    leaves = np.setdiff1d(np.arange(len(parents)), internal)
    tips = jax.vmap(_compose)(nodes[indices[leaves]], local[leaves])
    order = np.argsort(np.concatenate((internal, leaves)))
    return jnp.concatenate((nodes, tips))[order]


def _compose_levels(incoming: np.ndarray, internal: np.ndarray, local: Array) -> Array:
    """Compose independent internal motions together at each depth.

    Args:
        incoming: Parent indices in the compact internal node table.
        internal: Traversal indices of internal nodes.
        local: Relative motions of all nodes.

    Returns:
        World motions in internal node order.
    """
    # The known identity at node zero seeds the first level.
    schedule = LevelSchedule.from_parents(incoming[1:] - 1)
    internal = internal[1:]
    batches = [local[:1]]

    def advance(parent: Array, inputs: tuple[Array, Array]) -> tuple[Array, Array]:
        """Advance all internal nodes of one level.

        Args:
            parent: Motions at the preceding level.
            inputs: Parent offsets and local increments.

        Returns:
            Composed motions as both carry and output.
        """
        offsets, increments = inputs
        result = jax.vmap(_compose)(parent[offsets], increments)
        return result, result

    # Trace once per run of equal widths, even for long parallel chains.
    last = local[:1]
    for run in schedule.runs:
        rows = run.nodes
        offsets = run.parent_indices
        width = rows.shape[1]
        increments = local[internal[rows]]
        if len(rows) == 1:
            last, _ = advance(last, (offsets[0], increments[0]))
            batches.append(last)
        else:
            # The first level may fork or shrink relative to the carry.
            last, motions = jax.lax.scan(
                advance,
                last[offsets[0]],
                (np.vstack([np.arange(width), offsets[1:]]), increments),
            )
            batches.append(motions.reshape(-1, *local.shape[1:]))
    order = np.concatenate(([0], schedule.order + 1))
    return jnp.concatenate(batches)[order]


def eval_motion(
    motion_traversal: traversal.Traversal,
    packed_params: Array,
    q: Array,
    v: Array,
    material_coordinates: Array,
    velocity_directions: Array,
    com: Array,
) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
    """Evaluate center motion and compressed spatial columns together.

    Args:
        motion_traversal: Tree motion and mass targets.
        packed_params: Packed physical fields for one world.
        q: Configuration in storage order.
        v: Generalized velocities.
        material_coordinates: Material coordinates in traversal order.
        velocity_directions: One simultaneous velocity direction per local block column.
        com: Center of mass offsets in local coordinates.

    Returns:
        Center poses, node positions, motion columns at each node origin,
        angular velocities, angular and linear bias accelerations, and validity.
        Positions are relative to the root translation. All vectors use world axes.
    """

    def rate(x: Array, velocity: Array) -> Array:
        """Map free root velocities to quaternion rates.

        Args:
            x: Configuration in storage order.
            velocity: One velocity vector or a matrix of velocity directions.

        Returns:
            Configuration rates with the same trailing axes.
        """
        if x.size == v.size:
            return velocity
        return jnp.concatenate(
            (configuration_rate_matrix(x[:7]) @ velocity[:6], velocity[6:])
        )

    def local_velocity(x: Array) -> tuple[Array, tuple[Array, Array, Array]]:
        """Differentiate only the independent joint and Magnus increments.

        Args:
            x: Trial configuration.

        Returns:
            Time derivative, with local poses, compressed variations and
            the validity flag as auxiliary data.
        """
        pose, push, valid = jax.linearize(
            lambda y: eval_relative_motion(
                motion_traversal, packed_params, y, material_coordinates
            ),
            x,
            has_aux=True,
        )
        variations = jax.vmap(push, in_axes=1, out_axes=1)(rate(x, velocity_directions))
        return push(rate(x, v)), (pose, variations, valid)

    velocity, pose_ddot, (poses, variations, valid) = jax.jvp(
        local_velocity, (q,), (rate(q, v),), has_aux=True
    )
    # Omit common translations before composing the small link displacements.
    # Strip only the pose values after differentiation so moving roots retain
    # their velocity columns and their contributions to bias acceleration.
    for node in motion_traversal.root_translations:
        poses = poses.at[node, :3, 3].set(0)
    local = jnp.concatenate(
        (poses[:, None], variations, velocity[:, None], pose_ddot[:, None]), axis=1
    )
    world = _traverse(motion_traversal, local)
    poses = world[:, 0]
    columns = point_jacobians(poses, jnp.moveaxis(world[:, 1:-2], 1, -1))
    samples = world[motion_traversal.targets]
    centers = samples[:, 0]
    rotation = centers[:, :3, :3]
    centers = centers.at[:, :3, 3].add(
        (small_matrix_product(rotation, com[..., None]))[..., 0]
    )
    first = samples[:, -2, :3, :3]
    second = samples[:, -1, :3]
    omega = jax.vmap(vee)(small_matrix_product(first, rotation.mT))
    # The centrifugal part of R'' R^T is symmetric and vanishes under vee.
    alpha = jax.vmap(vee)(small_matrix_product(second[:, :, :3], rotation.mT))
    acceleration = (
        second[:, :, 3]
        + (small_matrix_product(second[:, :, :3], com[..., None]))[..., 0]
    )
    return centers, poses[:, :3, 3], columns, omega, alpha, acceleration, valid


def attachment_motion_maps(
    positions: Array,
    columns: Array,
    anchors: np.ndarray,
    targets: np.ndarray,
    *,
    centers: Array | None = None,
) -> tuple[Array, Array]:
    """Map incoming and local velocities to motion at a child or mass center.

    Args:
        positions: World positions of traversal nodes in meters.
        columns: Angular and linear velocity columns at each node origin.
        anchors: Incoming node index of the owning block for each target.
        targets: Last moving node of each target within its block.
        centers: World positions of the mass centers in meters. Omit to
            evaluate motion at the target origins.

    Returns:
        Angular and linear motion maps in world axes. The first six
        columns transport the incoming twist from the block attachment.
        The remaining columns act on the block's generalized velocities.
    """
    # Each direction excites the same coordinate in successive blocks. Subtract
    # the incoming rigid motion at the target to isolate this block's modes.
    incoming = columns[anchors]
    relative = columns[targets] - incoming
    displacement = positions[targets] - positions[anchors]
    angular = relative[:, :3]
    linear = relative[:, 3:] + small_matrix_product(
        jax.vmap(skew)(displacement), incoming[:, :3]
    )
    if centers is not None:
        # Include fixed spacers and off-axis centers of mass after the last
        # moving node. Only relative distances enter the inertia projection.
        linear -= small_matrix_product(
            jax.vmap(skew)(centers - positions[targets]), angular
        )
        displacement = centers - positions[anchors]
    identity = jnp.broadcast_to(jnp.eye(3, dtype=columns.dtype), (len(targets), 3, 3))
    return (
        jnp.concatenate((identity, jnp.zeros_like(identity), angular), axis=-1),
        jnp.concatenate((-jax.vmap(skew)(displacement), identity, linear), axis=-1),
    )
