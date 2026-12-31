"""Propagate compact twist vectors on the CPU."""

from collections.abc import Callable
from dataclasses import replace
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ....mechanics import traversal
from ....mechanics.blocks import BlockSchedule
from ...math.lie_algebra import se2, se3
from ...math.lie_algebra.so3 import vee
from ...math.linear_algebra import small_matrix_product
from ..kinematics import (
    block_entrances,
    compose_block_motion,
    compose_tree,
    point_jacobians,
)
from ..links import eval_link_motion


def _motion_matrix_product_cpu(left: Array, right: Array) -> Array:
    """Multiply matrices for pose and motion propagation on the CPU.

    Preserve the explicit FP32 reduction order because rotation errors
    accumulate along a chain. Use native matrix multiplication for FP64.

    Args:
        left: Matrix with shape (..., m, k).
        right: Matrix with shape (..., k, n) and broadcastable batch axes.

    Returns:
        Matrix product with shape (..., m, n).
    """
    if left.dtype == jnp.float32:
        return small_matrix_product(left, right)
    return jnp.matmul(left, right)


def _compose_node_motion_cpu(
    parent: Array, local: Array, *, compute_bias: bool
) -> Array:
    """Propagate angular and linear columns through a moving attachment.

    Args:
        parent: Rows for rotation, position, then pairs of angular and linear vectors.
        local: Child increment with the same ordering in parent axes.
        compute_bias: Treat the final two vector pairs as velocity and acceleration.

    Returns:
        Child pose and motion in world axes at the child origin.
    """
    rotated = _motion_matrix_product_cpu(
        jnp.concatenate((local[:3].T, local[3:])), parent[:3].T
    )
    angular = parent[4::2]
    shift = jnp.cross(angular, rotated[3])
    spin = angular + rotated[4::2]
    linear = parent[5::2] + rotated[5::2] + shift
    if compute_bias:
        # The moving axes contribute angular transport, centripetal and
        # twice the relative translational velocity to the acceleration.
        alpha = spin[-1] + jnp.cross(angular[-2], rotated[-4])
        acceleration = linear[-1] + jnp.cross(angular[-2], shift[-2] + 2 * rotated[-3])
        spin = jnp.concatenate((spin[:-1], alpha[None]))
        linear = jnp.concatenate((linear[:-1], acceleration[None]))
    motion = jnp.stack((spin, linear), axis=1).reshape(-1, 3)
    return jnp.concatenate((rotated[:3].T, (parent[3] + rotated[3])[None], motion))


def _strain_columns(
    motion_traversal: traversal.Traversal,
    packed_params: Array,
    q: Array,
    reference_abscissas: Array,
    directions: Array,
) -> Array:
    """Differentiate spatial strain increments before composing transforms.

    Args:
        motion_traversal: Fixed mounts and spatial strain groups.
        packed_params: Physical fields of one world.
        q: Generalized coordinates.
        reference_abscissas: Sampling positions in traversal order.
        directions: Compressed configuration directions by column.

    Returns:
        Angular and origin velocity columns in parent axes for each node.
    """
    groups = motion_traversal.motion_groups
    steps = jnp.asarray(motion_traversal.steps, dtype=q.dtype)

    def increments(configuration: Array) -> Array:
        """Concatenate the groups in traversal packing order.

        Args:
            configuration: Generalized coordinates of one world.

        Returns:
            Six exponential coordinates for each spatial interval.
        """
        values, _ = eval_link_motion(
            motion_traversal, steps, packed_params, configuration, reference_abscissas
        )
        return jnp.concatenate(values)

    xi, push = jax.linearize(increments, q)
    rates = jax.vmap(push, in_axes=1, out_axes=-1)(directions)
    columns = jax.vmap(se3.exp_origin_jacobian)(xi) @ rates
    fixed = jnp.zeros((len(groups.fixed), 6, directions.shape[1]), dtype=q.dtype)
    return jnp.concatenate((fixed, columns))[groups.order]


def compose_motion_cpu(
    motion_traversal: traversal.Traversal,
    poses: Array,
    variations: Array,
    velocity: Array,
    bias: Array,
    com: Array,
    retained_columns: Array | None,
    *,
    strain_inputs: tuple[Array, Array, Array, Array] | None,
    block_schedule: BlockSchedule | None,
    compute_bias: bool,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Compose compact twist vectors in one traversal.

    Args:
        motion_traversal: Tree schedule and sample indices.
        strain_inputs: Physical fields, configuration, sample positions and directions for spatial rods.
        poses: Relative transforms with common root translation removed.
        variations: Independent local transform derivatives by compressed direction.
        velocity: Directional transform rates, unused for inertia alone.
        bias: Second transform derivatives at zero generalized acceleration.
        com: Center offsets in the local frames.
        block_schedule: Block entrances for local derivatives, if requested.
        retained_columns: Compatible velocity columns from projection, if available.
        compute_bias: Propagate velocities and bias accelerations.

    Returns:
        Center poses, node positions, velocity columns, angular velocities,
        angular accelerations and center accelerations in world axes.
    """
    if retained_columns is not None:
        columns = jnp.empty((len(poses), 6, 0), dtype=poses.dtype)
    elif strain_inputs is not None:
        columns = _strain_columns(motion_traversal, *strain_inputs)
    else:
        columns = point_jacobians(poses, jnp.moveaxis(variations, 1, -1))
    rates = ()
    if compute_bias:
        # The symmetric centrifugal term drops out of the angular projection.
        derivatives = jnp.stack((velocity, bias), axis=1)
        rotation = poses[:, None, :3, :3]
        spin = jax.vmap(jax.vmap(vee))(
            _motion_matrix_product_cpu(derivatives[:, :, :3, :3], rotation.mT)
        )
        rates = (jnp.concatenate((spin, derivatives[:, :, :3, 3]), axis=-1),)
    vectors = jnp.concatenate((columns.mT, *rates), axis=1)
    local = jnp.concatenate(
        (poses[:, :3, :3], poses[:, None, :3, 3], vectors.reshape(len(poses), -1, 3)),
        axis=1,
    )
    world = compose_block_motion(
        motion_traversal,
        local,
        partial(_compose_node_motion_cpu, compute_bias=compute_bias),
        block_schedule,
        4,
        2 * columns.shape[-1],
    )
    positions = world[:, 3]
    width = columns.shape[-1]
    if retained_columns is None:
        columns = world[:, 4 : 4 + 2 * width].reshape(len(world), width, 6).mT
    else:
        columns = retained_columns
    samples = world[motion_traversal.targets]
    rotation = samples[:, :3]
    offset = _motion_matrix_product_cpu(rotation, com[..., None])[..., 0]
    centers = jnp.broadcast_to(jnp.eye(4, dtype=poses.dtype), (len(samples), 4, 4))
    centers = (
        centers.at[:, :3, :3].set(rotation).at[:, :3, 3].set(samples[:, 3] + offset)
    )
    if not compute_bias:
        zero = jnp.zeros_like(com)
        return centers, positions, columns, zero, zero, zero
    omega, alpha = samples[:, -4], samples[:, -2]
    acceleration = (
        samples[:, -1]
        + jnp.cross(alpha, offset)
        + jnp.cross(omega, jnp.cross(omega, offset))
    )
    return centers, positions, columns, omega, alpha, acceleration


def compose_planar_motion_cpu(
    motion_traversal: traversal.Traversal,
    increments: Array,
    v: Array,
    velocity_directions: Array,
    retained_columns: Array | None,
    *,
    push: Callable[[Array], Array],
    block_schedule: BlockSchedule | None,
    compute_bias: bool,
) -> tuple[Array, Array, Array]:
    """Differentiate planar blocks independently while transporting full velocity.

    Args:
        motion_traversal: Nodes and attachments in traversal order.
        increments: Relative angles and translations.
        v: Generalized velocity.
        velocity_directions: Generalized directions for the local columns.
        retained_columns: Compatible node columns at the current pose, if available.
        push: Differential mapping generalized velocities to local pose rates.
        block_schedule: Local coordinate ownership, or None for full directions.
        compute_bias: Include velocity for directional acceleration.

    Returns:
        Node velocity, pose and angular and linear columns in world axes.
    """

    def poses_at(local: Array) -> Array:
        """Compose planar increments in traversal order.

        Args:
            local: Parent relative poses.

        Returns:
            Poses in world axes.
        """
        return compose_tree(motion_traversal, local, se2.compose_pose)

    # In SE(2) the derivative of exp_pose already gives angular velocity
    # and origin velocity. SE(3) must recover angular velocity separately.
    poses, transport = jax.linearize(poses_at, increments)
    velocity = transport(push(v)) if compute_bias else jnp.zeros_like(poses)
    if retained_columns is not None:
        return velocity, poses, retained_columns

    starts = block_entrances(motion_traversal, block_schedule)
    if starts is not None:
        # Differentiate each block in its own tree. Hold the incoming
        # frame fixed only for the local differential, so outer derivatives
        # still account for changes in the ancestor configuration.
        steps = motion_traversal.steps.copy()
        parents = steps[starts, traversal.PARENT].astype(np.int32)
        steps[starts, traversal.PARENT] = 0
        forest = replace(motion_traversal, steps=steps)

        def block_poses(local: Array) -> Array:
            """Evaluate each block from its incoming frame.

            Args:
                local: Relative poses in traversal order.

            Returns:
                Node poses with independent block roots.
            """
            roots = jax.vmap(se2.compose_pose)(poses[parents], local[starts])
            return compose_tree(forest, local.at[starts].set(roots), se2.compose_pose)

        _, transport = jax.linearize(block_poses, increments)

    local = jax.vmap(push, in_axes=1, out_axes=-1)(velocity_directions)
    columns = jax.vmap(transport, in_axes=-1, out_axes=-1)(local)
    columns = jnp.pad(columns, ((0, 0), (2, 1), (0, 0)))
    return velocity, poses, columns
