"""Transport local pose variations, velocities and bias accelerations in one tree traversal."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ...mechanics import traversal
from ...mechanics.blocks import BlockSchedule, elimination_schedule
from ..math.lie_algebra.so3 import skew, vee
from ..math.linear_algebra import small_matrix_product
from .configuration import configuration_rate_matrix
from .kinematics import compose_block_motion, eval_relative_motion, point_jacobians


def _compose_node_motion(parent: Array, local: Array, *, compute_bias: bool) -> Array:
    """Propagate angular and linear columns through a moving attachment.

    Args:
        parent: Rows for rotation, position, then pairs of angular and linear vectors.
        local: Child increment with the same ordering in parent axes.
        compute_bias: Treat the final two vector pairs as velocity and acceleration.

    Returns:
        Child pose and motion in world axes at the child origin.
    """
    rotated = small_matrix_product(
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
    block_schedule: BlockSchedule | None = None,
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
        block_schedule: Reset local derivatives at each entrance when supplied.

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
        if retained_columns is None:
            variations = jax.vmap(push, in_axes=1, out_axes=-1)(
                rate(x, velocity_directions)
            )
            columns = point_jacobians(pose, variations)
        else:
            columns = jnp.empty((len(pose), 6, 0), dtype=x.dtype)
        if compute_bias:
            derivative = push(rate(x, v))
            spin = jax.vmap(vee)(
                small_matrix_product(derivative[:, :3, :3], pose[:, :3, :3].mT)
            )
            velocity = jnp.concatenate((spin, derivative[:, :3, 3]), axis=1)
        else:
            velocity = jnp.zeros((len(pose), 6), dtype=x.dtype)
        return velocity, (pose, columns, valid)

    if compute_bias:
        velocity, bias, (poses, columns, valid) = jax.jvp(
            local_velocity, (q,), (rate(q, v),), has_aux=True
        )
        rates = (velocity[:, None], bias[:, None])
    else:
        _, (poses, columns, valid) = local_velocity(q)
        rates = ()
    for node in motion_traversal.root_translations:
        poses = poses.at[node, :3, 3].set(0)
    vectors = jnp.concatenate((columns.mT, *rates), axis=1)
    local = jnp.concatenate(
        (poses[:, :3, :3], poses[:, None, :3, 3], vectors.reshape(len(poses), -1, 3)),
        axis=1,
    )
    world = compose_block_motion(
        motion_traversal,
        local,
        partial(_compose_node_motion, compute_bias=compute_bias),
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
    offset = small_matrix_product(rotation, com[..., None])[..., 0]
    centers = jnp.broadcast_to(jnp.eye(4, dtype=q.dtype), (len(samples), 4, 4))
    centers = (
        centers.at[:, :3, :3].set(rotation).at[:, :3, 3].set(samples[:, 3] + offset)
    )
    if not compute_bias:
        zero = jnp.zeros_like(com)
        return centers, positions, columns, zero, zero, zero, valid
    omega, alpha = samples[:, -4], samples[:, -2]
    acceleration = (
        samples[:, -1]
        + jnp.cross(alpha, offset)
        + jnp.cross(omega, jnp.cross(omega, offset))
    )
    return centers, positions, columns, omega, alpha, acceleration, valid


def eval_mass_motion(
    motion_traversal: traversal.Traversal,
    packed_params: Array,
    q: Array,
    v: Array,
    reference_abscissas: Array,
    com: Array,
    *,
    compute_bias: bool,
    retained_columns: Array | None,
) -> tuple[Array, Array, Array | None, Array]:
    """Expand compressed columns only at the mass centers used by dense assembly.

    Args:
        motion_traversal: Tree and mass targets in assembly order.
        packed_params: Physical input values for one world.
        q: Configuration in storage coordinates.
        v: Generalized velocities.
        reference_abscissas: Material endpoints in traversal order.
        com: Local center offsets.
        compute_bias: Request the directional acceleration at each center.
        retained_columns: Full center columns from a compatible physical solve.

    Returns:
        Center transforms, full point Jacobians, optional bias acceleration
        and the validity of the local increments.
    """
    schedule = elimination_schedule(motion_traversal)
    local = schedule.local_columns
    directions = jnp.eye(schedule.width, dtype=q.dtype)[local]
    frames, positions, columns, _, alpha, linear, valid = eval_motion(
        motion_traversal,
        packed_params,
        q,
        v,
        reference_abscissas,
        directions,
        com,
        compute_bias=compute_bias,
        retained_columns=retained_columns,
        block_schedule=schedule,
    )
    if retained_columns is None:
        if schedule.width == v.size:
            nodes = motion_traversal.targets
            angular = columns[nodes, :3]
            shift = frames[:, :3, 3] - positions[nodes]
            linear_columns = columns[nodes, 3:] - small_matrix_product(
                jax.vmap(skew)(shift), angular
            )
        else:
            nodes = schedule.column_targets(len(com))
            relative = columns.mT[nodes, local]
            shift = frames[:, None, :3, 3] - positions[nodes]
            angular = relative[:, :, :3].mT
            linear_columns = (
                relative[:, :, 3:] + jnp.cross(relative[:, :, :3], shift)
            ).mT
        columns = jnp.concatenate((angular, linear_columns), axis=1)
    acceleration = jnp.concatenate((alpha, linear), axis=1) if compute_bias else None
    return frames, columns, acceleration, valid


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
    displacement = positions[targets] - positions[anchors]
    angular = columns[targets, :3]
    linear = columns[targets, 3:]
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
