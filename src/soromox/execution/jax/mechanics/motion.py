"""Transport local pose variations, velocities and bias accelerations in one tree traversal."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ...mechanics import traversal
from ..math.lie_algebra.so3 import skew, vee
from ..math.linear_algebra import small_matrix_product
from .configuration import configuration_rate_matrix
from .kinematics import compose_tree, eval_relative_motion, point_jacobians


def _compose(parent: Array, local: Array, *, compute_bias: bool) -> Array:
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


def eval_motion(
    motion_traversal: traversal.Traversal,
    packed_params: Array,
    q: Array,
    v: Array,
    reference_abscissas: Array,
    velocity_directions: Array,
    com: Array,
    *,
    compute_bias: bool = True,
    retained_columns: Array | None = None,
) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
    """Evaluate center motion and compressed spatial columns together.

    Args:
        motion_traversal: Tree motion and mass targets.
        packed_params: Packed physical fields for one world.
        q: Configuration in storage order.
        v: Generalized velocities.
        reference_abscissas: Reference abscissas in traversal order.
        velocity_directions: One simultaneous velocity direction per local block column.
        com: Center of mass offsets in local coordinates.
        compute_bias: Evaluate velocity and bias acceleration for force assembly.
        retained_columns: Compressed columns from projection at the same configuration.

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
                motion_traversal, packed_params, y, reference_abscissas
            ),
            x,
            has_aux=True,
        )
        # Projection changes velocity. Only the configuration variations survive.
        variations = (
            jax.vmap(push, in_axes=1, out_axes=1)(rate(x, velocity_directions))
            if retained_columns is None
            else pose[:, None, ...][:, :0]
        )
        return push(rate(x, v)), (pose, variations, valid)

    if compute_bias:
        velocity, pose_ddot, (poses, variations, valid) = jax.jvp(
            local_velocity, (q,), (rate(q, v),), has_aux=True
        )
        rates = (velocity[:, None], pose_ddot[:, None])
    else:
        _, (poses, variations, valid) = local_velocity(q)
        rates = ()
    # Omit common translations before composing the small link displacements.
    # Strip only the pose values after differentiation so moving roots retain
    # their velocity columns and their contributions to bias acceleration.
    for node in motion_traversal.root_translations:
        poses = poses.at[node, :3, 3].set(0)
    local = jnp.concatenate((poses[:, None], variations, *rates), axis=1)
    world = compose_tree(
        motion_traversal, local, partial(_compose, compute_bias=compute_bias)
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
        return centers, poses[:, :3, 3], columns, zero, zero, zero, valid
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
