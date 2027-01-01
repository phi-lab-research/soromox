"""Transport local pose variations, velocities and bias accelerations through a tree."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ...mechanics import traversal
from ...mechanics.blocks import BlockSchedule, elimination_schedule
from ..math.lie_algebra.so3 import skew
from ..math.linear_algebra import motion_matrix_product, small_matrix_product
from .inertia import SpatialMotionColumns
from .kinematics import (
    compose_block_motion,
    compose_node_motion,
    compose_tree,
    eval_planar_increments,
    eval_relative_motion,
)


def eval_motion(
    motion_traversal: traversal.Traversal,
    packed_params: Array,
    q: Array,
    v: Array,
    reference_abscissas: Array,
    velocity_directions: Array | None,
    com: Array,
    *,
    compute_bias: bool = True,
    retained_columns: Array | SpatialMotionColumns | None = None,
    block_schedule: BlockSchedule | None = None,
) -> tuple[Array, Array, Array | SpatialMotionColumns, Array, Array, Array, Array]:
    """Evaluate center motion and compressed motion columns together.

    Args:
        motion_traversal: Tree motion and mass targets.
        packed_params: Packed physical fields for one world.
        q: Configuration in storage order.
        v: Generalized velocities.
        reference_abscissas: Reference abscissas in traversal order.
        velocity_directions: Arbitrary direction columns, or None to evaluate
            the canonical local columns of block_schedule.
        com: Center of mass offsets in local coordinates.
        compute_bias: Evaluate velocity and bias acceleration for force assembly.
        retained_columns: Compressed columns from projection at the same configuration.
        block_schedule: Reset local derivatives at each entrance when supplied.

    Returns:
        Center poses, node positions, motion columns at each node origin,
        angular velocities, angular and linear bias accelerations, and validity.
        Planar mechanics returns xy centers and origins, three rows per column,
        scalar spins and two linear components. Positions are relative to the root translation. All vectors use world axes.

    Raises:
        ValueError: If both velocity_directions and block_schedule are omitted.
    """

    # A schedule also describes where to reset incoming derivatives. Its
    # presence alone does not imply that caller-supplied directions are local.
    local_columns = None
    if velocity_directions is None:
        if block_schedule is None:
            raise ValueError("Local velocity directions require a block schedule")
        local_columns = block_schedule.local_columns
        velocity_directions = jnp.eye(block_schedule.width, dtype=q.dtype)[
            local_columns
        ]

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
            local_columns,
        )

    directions = (
        velocity_directions if retained_columns is None else velocity_directions[:, :0]
    )
    width = directions.shape[1]
    if compute_bias:
        directions = jnp.column_stack((directions, v))
    local, valid = eval_relative_motion(
        motion_traversal,
        packed_params,
        q,
        reference_abscissas,
        directions=directions,
        local_columns=local_columns,
        compute_bias=compute_bias,
    )
    for node in motion_traversal.root_translations:
        local = local.at[node, 3].set(0)
    world = compose_block_motion(
        motion_traversal,
        local,
        partial(compose_node_motion, compute_bias=compute_bias),
        block_schedule,
        4,
        2 * width,
    )
    positions = world[:, 3]
    if retained_columns is None:
        directions = world[:, 4 : 4 + 2 * width].reshape(len(world), width, 2, 3)
        columns = SpatialMotionColumns(directions[:, :, 0].mT, directions[:, :, 1].mT)
    else:
        columns = retained_columns
    samples = world[motion_traversal.targets]
    rotation = samples[:, :3]
    offset = motion_matrix_product(rotation, com[..., None])[..., 0]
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
    retained_columns: Array | SpatialMotionColumns | None,
) -> tuple[Array, Array | SpatialMotionColumns, Array | None, Array]:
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
        Planar centers (sites, 2) or spatial transforms (sites, 4, 4), point
        velocity maps, optional bias accelerations
        (sites, components) and increment validity. Planar motion uses three
        components and spatial motion uses six.
    """
    schedule = elimination_schedule(motion_traversal)
    local = schedule.local_columns
    frames, positions, columns, _, alpha, linear, valid = eval_motion(
        motion_traversal,
        packed_params,
        q,
        v,
        reference_abscissas,
        velocity_directions=None,
        com=com,
        compute_bias=compute_bias,
        retained_columns=retained_columns,
        block_schedule=schedule,
    )
    if motion_traversal.is_planar:
        if retained_columns is None:
            widths = schedule.blocks[:, 1] - schedule.blocks[:, 0]
            nodes = schedule.block_targets(len(com))
            if np.all(widths == schedule.width):
                shifted = shift_planar_columns(
                    columns[nodes], frames[:, None] - positions[nodes]
                )
                columns = shifted.swapaxes(1, 2).reshape(len(com), 3, v.size)
            else:
                nodes = np.repeat(nodes, widths, axis=1)
                relative = columns.mT[nodes, local][..., None]
                columns = shift_planar_columns(
                    relative, frames[:, None] - positions[nodes]
                )[..., 0].mT
    elif retained_columns is None:
        if schedule.width == v.size:
            nodes = motion_traversal.targets
            angular = columns.angular[nodes]
            shift = frames[:, :3, 3] - positions[nodes]
            linear_columns = columns.linear[nodes] - small_matrix_product(
                jax.vmap(skew)(shift), angular
            )
        elif np.all(schedule.blocks[:, 1] - schedule.blocks[:, 0] == schedule.width):
            # Translate all columns of each block from the same origin once.
            nodes = schedule.block_targets(len(com))
            shift = frames[:, None, :3, 3] - positions[nodes]
            spin = columns.angular[nodes]
            shifted = columns.linear[nodes] - small_matrix_product(
                jax.vmap(jax.vmap(skew))(shift), spin
            )
            angular = spin.swapaxes(1, 2).reshape(len(com), 3, v.size)
            linear_columns = shifted.swapaxes(1, 2).reshape(len(com), 3, v.size)
        else:
            widths = schedule.blocks[:, 1] - schedule.blocks[:, 0]
            nodes = np.repeat(schedule.block_targets(len(com)), widths, axis=1)
            spin = columns.angular.mT[nodes, local]
            shift = frames[:, None, :3, 3] - positions[nodes]
            angular = spin.mT
            linear_columns = (
                columns.linear.mT[nodes, local] + jnp.cross(spin, shift)
            ).mT
        columns = SpatialMotionColumns(angular, linear_columns)
    acceleration = jnp.concatenate((alpha, linear), axis=1) if compute_bias else None
    return frames, columns, acceleration, valid


def shift_planar_columns(columns: Array, displacement: Array) -> Array:
    """Translate planar motion columns between points in world axes.

    Args:
        columns: Angular z and linear xy rows, followed by the column axis.
        displacement: Target minus source in xy coordinates.

    Returns:
        Columns at the target with the original angular row.
    """
    spin = columns[..., 0, :]
    x = columns[..., 1, :] - displacement[..., 1, None] * spin
    y = columns[..., 2, :] + displacement[..., 0, None] * spin
    return jnp.stack((spin, x, y), axis=-2)


def planar_attachment_map(
    positions: Array,
    columns: Array,
    anchors: np.ndarray,
    targets: np.ndarray,
    *,
    centers: Array | None = None,
    incoming: bool = True,
) -> Array:
    """Transport a planar block's incoming and internal velocities to its targets.

    Args:
        positions: Node positions in the world xy plane.
        columns: Local velocity columns at the node origins.
        anchors: Node indices at block entrances.
        targets: Last moving nodes of the targets.
        centers: Shifted target positions for mass projection.
        incoming: Include the three incoming columns for nonroot blocks.

    Returns:
        Three motion rows per target in angular z, linear x, linear y order.
    """
    local = columns[targets]
    if centers is None:
        centers = positions[targets]
    else:
        local = shift_planar_columns(local, centers - positions[targets])
    if not incoming:
        return local
    identity = jnp.broadcast_to(jnp.eye(3, dtype=columns.dtype), (len(targets), 3, 3))
    return jnp.concatenate(
        (shift_planar_columns(identity, centers - positions[anchors]), local), axis=2
    )


def attachment_motion_maps(
    positions: Array,
    columns: SpatialMotionColumns,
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
    angular = columns.angular[targets]
    linear = columns.linear[targets]
    if centers is not None:
        # Include fixed spacers and off-axis centers of mass after the last
        # moving node. Only relative distances enter the inertia projection.
        linear -= small_matrix_product(
            jax.vmap(skew)(centers - positions[targets]), angular
        )
        displacement = centers - positions[anchors]
    identity = jnp.broadcast_to(jnp.eye(3, dtype=angular.dtype), (len(targets), 3, 3))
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
    local_columns: np.ndarray | None,
) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
    """Propagate motion and center accelerations entirely in the world xy plane.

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
        local_columns: Local column per velocity index for canonical directions.

    Returns:
        Center positions, node origins, angular and linear columns, angular rates,
        angular and center bias accelerations and validity.
    """
    directions = (
        velocity_directions if retained_columns is None else velocity_directions[:, :0]
    )
    width = directions.shape[1]
    if compute_bias:
        directions = jnp.column_stack((directions, v))
    increments, valid = eval_planar_increments(
        motion_traversal,
        packed_params,
        q,
        reference_abscissas,
        directions,
        compute_bias,
        local_columns=local_columns,
    )
    compose = partial(_compose_planar_motion, compute_bias=compute_bias)
    if motion_traversal.increments_in_world_frame:
        world = increments
        columns = (
            retained_columns
            if retained_columns is not None
            else world[:, 1 : 1 + width].mT
        )
    elif (
        width
        and block_schedule is not None
        and not len(block_schedule.prefixes)
        and np.all(motion_traversal.steps[1:, traversal.KIND] == traversal.BACKBONE)
        and np.all(
            motion_traversal.steps[1:, traversal.STOP]
            > motion_traversal.steps[1:, traversal.START]
        )
    ):
        # Each increment owns its entire local Jacobian. Only transport
        # poses, velocities and bias through the tree, then rotate all
        # independent columns together at their parent orientations.
        records = jnp.concatenate(
            (increments[:, :1], increments[:, 1 + width :]), axis=1
        )
        world = compose_tree(motion_traversal, records, compose)
        parents = motion_traversal.steps[:, traversal.PARENT].astype(int)
        angle = world[parents, 0, :1]
        c, s = jnp.cos(angle), jnp.sin(angle)
        spin, x, y = jnp.moveaxis(increments[:, 1 : 1 + width], -1, 0)
        local = jnp.stack((spin, c * x - s * y, s * x + c * y), axis=1)
        columns = local
    else:
        world = compose_block_motion(
            motion_traversal, increments, compose, block_schedule, 1, width
        )
        columns = (
            retained_columns
            if retained_columns is not None
            else world[:, 1 : 1 + width].mT
        )
    poses = world[:, 0]
    velocity = world[:, -2] if compute_bias else jnp.zeros_like(poses)
    bias = world[:, -1] if compute_bias else jnp.zeros_like(poses)
    sites = motion_traversal.targets
    origins = poses[:, 1:]
    angle = poses[sites, 0]
    c, s = jnp.cos(angle), jnp.sin(angle)
    x, y = com[:, 0], com[:, 1]
    offset = jnp.stack((c * x - s * y, s * x + c * y), axis=1)
    centers = origins[sites] + offset
    spin = velocity[sites, :1]
    alpha = bias[sites, :1]
    tangent = jnp.stack((-offset[:, 1], offset[:, 0]), axis=1)
    acceleration = bias[sites, 1:] + alpha * tangent - spin**2 * offset
    return centers, origins, columns, spin, alpha, acceleration, valid


def _compose_planar_motion(parent: Array, local: Array, *, compute_bias: bool) -> Array:
    """Propagate planar position, velocity columns and bias through one mount.

    Args:
        parent: Parent pose and motion rows in world axes.
        local: Child pose and motion rows in parent axes.
        compute_bias: Include centripetal and Coriolis terms in the last row.

    Returns:
        Child pose and motion rows in world axes.
    """
    angle = parent[0, 0]
    c, s = jnp.cos(angle), jnp.sin(angle)
    x, y = local[:, 1], local[:, 2]
    dx, dy = c * x - s * y, s * x + c * y
    spin = jnp.concatenate((jnp.zeros_like(parent[:1, 0]), parent[1:, 0]))
    x_rate, y_rate = dx - spin * dy[0], dy + spin * dx[0]
    if compute_bias:
        rate = spin[-2]
        x_rate = jnp.concatenate(
            (x_rate[:-1], (x_rate[-1] - rate * (rate * dx[0] + 2 * dy[-2]))[None])
        )
        y_rate = jnp.concatenate(
            (y_rate[:-1], (y_rate[-1] + rate * (2 * dx[-2] - rate * dy[0]))[None])
        )
    return parent + jnp.stack((local[:, 0], x_rate, y_rate), axis=1)


def eval_coriolis_columns(
    motion_traversal: traversal.Traversal,
    packed_params: Array,
    q: Array,
    v: Array,
    reference_abscissas: Array,
    com: Array,
) -> tuple[Array, Array, Array, Array]:
    """Propagate the velocity Jacobian and mixed bias in a single traversal.

    Args:
        motion_traversal: Tree and mass targets in assembly order.
        packed_params: Physical fields for one world.
        q: Configuration including any root quaternion.
        v: Generalized velocities.
        reference_abscissas: Material endpoints for this world.
        com: Center offsets in local axes.

    Returns:
        Site rotations, center Jacobians and half the velocity derivative
        of center bias acceleration, followed by the traversal validity flag.
    """
    directions = jnp.column_stack((jnp.eye(v.size, dtype=q.dtype), v))
    local, valid = eval_relative_motion(
        motion_traversal,
        packed_params,
        q,
        reference_abscissas,
        directions=directions,
        compute_bias=True,
        compute_mixed_bias=True,
    )
    samples = compose_tree(
        motion_traversal,
        local,
        partial(compose_node_motion, compute_bias=True, compute_mixed_bias=True),
        motion_traversal.targets,
    )
    rotation = samples[:, :3]
    offset = (rotation @ com[..., None]).mT
    angular = samples[:, 4::2]
    linear = samples[:, 5::2] + jnp.cross(angular, offset)
    spin = angular[:, : v.size]
    omega = angular[:, v.size : v.size + 1]
    centripetal = 0.5 * (
        jnp.cross(omega, jnp.cross(spin, offset))
        + jnp.cross(spin, jnp.cross(omega, offset))
    )
    columns = jnp.concatenate((spin, linear[:, : v.size]), axis=2)
    mixed = jnp.concatenate(
        (angular[:, v.size + 1 :], linear[:, v.size + 1 :] + centripetal), axis=2
    )
    return rotation, columns.mT, mixed.mT, valid
