"""Transport local pose variations, velocities and bias accelerations through a tree."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ...mechanics import traversal
from ...mechanics.blocks import BlockSchedule, elimination_schedule
from ..math.lie_algebra import se3
from ..math.lie_algebra.so3 import skew
from ..math.linear_algebra import small_matrix_product
from .configuration import configuration_rate_matrix
from .cpu.motion import compose_motion_cpu, compose_planar_motion_cpu
from .gpu.motion import compose_motion_gpu, compose_planar_motion_gpu
from .kinematics import (
    eval_planar_increments,
    eval_relative_motion,
)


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

    if motion_traversal.is_planar:
        return _planar_motion(
            motion_traversal,
            packed_params,
            q,
            v,
            reference_abscissas,
            velocity_directions,
            com,
            compute_bias,
            retained_columns,
            block_schedule,
        )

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
        return push(rate(x, v)) if compute_bias else jnp.zeros_like(pose), (
            pose,
            variations,
            valid,
        )

    if compute_bias:
        velocity, pose_ddot, (poses, variations, valid) = jax.jvp(
            local_velocity, (q,), (rate(q, v),), has_aux=True
        )
    else:
        _, (poses, variations, valid) = local_velocity(q)
        velocity = pose_ddot = jnp.zeros_like(poses)
    # Omit common translations before composing the small link displacements.
    # Strip only the pose values after differentiation so moving roots retain
    # their velocity columns and their contributions to bias acceleration.
    for node in motion_traversal.root_translations:
        poses = poses.at[node, :3, 3].set(0)
    # Only variable spatial rods with fixed mounts have a pure strain map.
    # XLA eliminates the unused transform variations on this CPU path.
    groups = motion_traversal.motion_groups
    strain_inputs = None
    if (
        q.dtype == jnp.float64
        and any(group.variable for group in groups.strain)
        and all(not group.planar for group in groups.strain)
        and np.isin(
            motion_traversal.steps[:, traversal.KIND],
            (traversal.FIXED, traversal.BACKBONE),
        ).all()
    ):
        strain_inputs = (packed_params, q, reference_abscissas, velocity_directions)
    composed = jax.lax.platform_dependent(
        poses,
        variations,
        velocity,
        pose_ddot,
        com,
        retained_columns,
        cpu=partial(
            compose_motion_cpu,
            motion_traversal,
            strain_inputs=strain_inputs,
            compute_bias=compute_bias,
            block_schedule=block_schedule,
        ),
        default=partial(
            compose_motion_gpu,
            motion_traversal,
            compute_bias=compute_bias,
            block_schedule=block_schedule,
        ),
    )
    if retained_columns is not None:
        return (*composed[:2], retained_columns, *composed[3:], valid)
    return (*composed, valid)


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
        elif np.all(schedule.blocks[:, 1] - schedule.blocks[:, 0] == schedule.width):
            # Translate all columns of each block from the same origin once.
            nodes = schedule.block_targets(len(com))
            relative = columns[nodes]
            shift = frames[:, None, :3, 3] - positions[nodes]
            spin = relative[:, :, :3]
            shifted = relative[:, :, 3:] - small_matrix_product(
                jax.vmap(jax.vmap(skew))(shift), spin
            )
            angular = spin.swapaxes(1, 2).reshape(len(com), 3, v.size)
            linear_columns = shifted.swapaxes(1, 2).reshape(len(com), 3, v.size)
        else:
            widths = schedule.blocks[:, 1] - schedule.blocks[:, 0]
            nodes = np.repeat(schedule.block_targets(len(com)), widths, axis=1)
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


def _planar_motion(
    motion_traversal: traversal.Traversal,
    packed_params: Array,
    q: Array,
    v: Array,
    reference_abscissas: Array,
    velocity_directions: Array,
    com: Array,
    compute_bias: bool,
    retained_columns: Array | None,
    block_schedule: BlockSchedule | None,
) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
    """Differentiate three-component poses before lifting at the mass sites.

    Args:
        motion_traversal: Planar increments and mass site targets.
        packed_params: Physical fields for one world.
        q: Generalized positions.
        v: Generalized velocities.
        reference_abscissas: Spatial endpoints of the increments.
        velocity_directions: Simultaneous local velocity directions.
        com: Center offsets in local axes.
        compute_bias: Request velocities and convective accelerations.
        retained_columns: Compatible columns at the current configuration.
        block_schedule: Block entrances for local derivatives, if requested.

    Returns:
        Center poses, node origins, angular and linear columns, angular rates,
        angular and center bias accelerations and validity.
    """
    evaluate = partial(
        eval_planar_increments,
        motion_traversal,
        packed_params,
        reference_abscissas=reference_abscissas,
    )

    def rates(x: Array) -> tuple[Array, tuple[Array, Array, Array]]:
        """Apply the planar differential at one configuration.

        Args:
            x: Planar trial configuration.

        Returns:
            Node rates with poses, columns and validity.
        """

        increments, push, ok = jax.linearize(evaluate, x, has_aux=True)
        velocity, poses, columns = jax.lax.platform_dependent(
            increments,
            v,
            velocity_directions,
            retained_columns,
            cpu=partial(
                compose_planar_motion_cpu,
                motion_traversal,
                push=push,
                block_schedule=block_schedule,
                compute_bias=compute_bias,
            ),
            default=partial(
                compose_planar_motion_gpu,
                motion_traversal,
                push=push,
                block_schedule=block_schedule,
                compute_bias=compute_bias,
            ),
        )
        return velocity, (poses, columns, ok)

    if compute_bias:
        velocity, bias, (poses, columns, valid) = jax.jvp(
            rates, (q,), (v,), has_aux=True
        )
    else:
        velocity, (poses, columns, valid) = rates(q)
        bias = velocity
    sites = motion_traversal.targets
    origins = jnp.pad(poses[:, 1:], ((0, 0), (0, 1)))
    centers = jax.vmap(se3.from_planar_pose)(poses[sites])
    offset = small_matrix_product(centers[:, :3, :3], com[..., None])[..., 0]
    centers = centers.at[:, :3, 3].add(offset)
    omega = jnp.pad(velocity[sites, :1], ((0, 0), (2, 0)))
    alpha = jnp.pad(bias[sites, :1], ((0, 0), (2, 0)))
    acceleration = (
        jnp.pad(bias[sites, 1:], ((0, 0), (0, 1)))
        + jnp.cross(alpha, offset)
        + jnp.cross(omega, jnp.cross(omega, offset))
    )
    return centers, origins, columns, omega, alpha, acceleration, valid
