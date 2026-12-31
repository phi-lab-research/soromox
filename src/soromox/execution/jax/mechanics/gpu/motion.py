"""Propagate homogeneous pose derivatives on the GPU."""

from collections.abc import Callable
from functools import partial

import jax
import jax.numpy as jnp
from jax import Array

from ....mechanics import traversal
from ....mechanics.blocks import BlockSchedule
from ...math.lie_algebra import se2
from ...math.lie_algebra.so3 import vee
from ...math.linear_algebra import small_matrix_product
from ..kinematics import compose_block_motion, point_jacobians


def _compose_node_motion_gpu(
    parent: Array, local: Array, *, compute_bias: bool
) -> Array:
    """Apply the first and second product rules to a moving attachment.

    Args:
        parent: World transform followed by compressed pose variations,
            the time derivative and the second derivative at zero acceleration.
        local: Relative transforms and derivatives in the same order.
        compute_bias: Include the second time derivative after the variation columns.

    Returns:
        World transform and derivatives for the child frame.
    """
    pose = small_matrix_product(parent[0], local[0])
    variations = small_matrix_product(parent[0], local[1:]) + small_matrix_product(
        parent[1:], local[0]
    )
    if not compute_bias:
        return jnp.concatenate((pose[None], variations))
    pose_ddot = variations[-1] + 2 * small_matrix_product(parent[-2], local[-2])
    return jnp.concatenate((pose[None], variations[:-1], pose_ddot[None]))


def compose_motion_gpu(
    motion_traversal: traversal.Traversal,
    poses: Array,
    variations: Array,
    velocity: Array,
    bias: Array,
    com: Array,
    retained_columns: Array | None,
    *,
    block_schedule: BlockSchedule | None,
    compute_bias: bool,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Compose homogeneous pose derivatives in one traversal.

    Args:
        motion_traversal: Tree schedule and sample indices.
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
    rates = (velocity[:, None], bias[:, None]) if compute_bias else ()
    local = jnp.concatenate((poses[:, None], variations, *rates), axis=1)
    world = compose_block_motion(
        motion_traversal,
        local,
        partial(_compose_node_motion_gpu, compute_bias=compute_bias),
        block_schedule,
        1,
        variations.shape[1],
    )
    poses = world[:, 0]
    columns = retained_columns
    if columns is None:
        columns = point_jacobians(
            poses, jnp.moveaxis(world[:, 1 : 1 + variations.shape[1]], 1, -1)
        )
    samples = world[motion_traversal.targets]
    centers = samples[:, 0]
    rotation = centers[:, :3, :3]
    centers = centers.at[:, :3, 3].add(
        (small_matrix_product(rotation, com[..., None]))[..., 0]
    )
    if not compute_bias:
        zero = jnp.zeros_like(com)
        return centers, poses[:, :3, 3], columns, zero, zero, zero
    first = samples[:, -2, :3, :3]
    second = samples[:, -1, :3]
    omega = jax.vmap(vee)(small_matrix_product(first, rotation.mT))
    # The centrifugal part of R'' R^T is symmetric and vanishes under vee.
    alpha = jax.vmap(vee)(small_matrix_product(second[:, :, :3], rotation.mT))
    acceleration = (
        second[:, :, 3]
        + (small_matrix_product(second[:, :, :3], com[..., None]))[..., 0]
    )
    return centers, poses[:, :3, 3], columns, omega, alpha, acceleration


def _compose_planar_node_motion_gpu(parent: Array, local: Array) -> Array:
    """Transport planar pose variations and velocity to a child.

    Args:
        parent: Parent pose followed by its derivatives.
        local: Relative pose and derivatives in parent axes.

    Returns:
        Child pose and derivatives in world axes.
    """
    pose, push = jax.linearize(se2.compose_pose, parent[0], local[0])
    return jnp.concatenate((pose[None], jax.vmap(push)(parent[1:], local[1:])))


def compose_planar_motion_gpu(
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
    """Propagate planar poses, velocity and columns together in one traversal.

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
    directions = (
        velocity_directions.T if retained_columns is None else velocity_directions.T[:0]
    )
    width = len(directions)
    if compute_bias:
        directions = jnp.concatenate((directions, v[None]))
    rates = jax.vmap(push, out_axes=1)(directions)
    local = jnp.concatenate((increments[:, None], rates), axis=1)
    world = compose_block_motion(
        motion_traversal,
        local,
        _compose_planar_node_motion_gpu,
        block_schedule,
        1,
        width,
    )
    columns = retained_columns
    if columns is None:
        columns = jnp.pad(world[:, 1 : 1 + width].mT, ((0, 0), (2, 1), (0, 0)))
    velocity = world[:, -1] if compute_bias else jnp.zeros_like(increments)
    return velocity, world[:, 0], columns
