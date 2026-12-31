# ruff: noqa: UP018
"""Propagate spatial motion over parent-relative increments of arbitrary width."""

import warp as wp

from ...mechanics import traversal
from ..math.lie_algebra import se2, se3, so2
from ..math.lie_algebra.jacobian_coefficients import (
    planar_left_jacobian_coefficients,
    spatial_left_jacobian_coefficients,
)
from ..math.spatial import Vec6d, angular_part, linear_part
from . import magnus
from .joints import eval_joint_motion
from .links import eval_link_motion
from .strain_basis import StrainBasisTable, strain_basis_column


@wp.struct
class Motion:
    """Pose and motion propagated along a traversal.

    Attributes:
        rotation: Rotation from the node frame to its reference frame.
        position: Node origin in reference axes, in meters.
        velocity: Spatial velocity with angular components first.
        bias_acceleration: Spatial acceleration at zero generalized acceleration.
    """

    rotation: wp.mat33d
    position: wp.vec3d
    velocity: Vec6d
    bias_acceleration: Vec6d


@wp.struct
class MotionWorkspace:
    """Device traversal shared by the dense and recursive evaluations.

    Attributes:
        steps: Parent indices, motion kinds and local coordinate slices.
        reference_abscissas: Reference endpoints in meters or link fractions, indexed by world and node.
        strain_basis: Shared strain component maps and mode values.
        targets: Output node indices in query order.
        poses: Writable motion records by world and node.
        motion_columns: Spatial velocity columns by world, node and coordinate.
        recursive: Whether to retain relative columns for force recursion.
        mount_position: Fixed world translation removed from the root mount.
        translation_node: Free, planar or sliding root increment, or zero.
        root_displacements: Removed translation in mount axes for closure frames.
    """

    steps: wp.array2d[wp.float64]
    reference_abscissas: wp.array2d[wp.float64]
    strain_basis: StrainBasisTable
    targets: wp.array[int]
    poses: wp.array2d[Motion]
    motion_columns: wp.array3d[Vec6d]
    recursive: bool
    mount_position: wp.vec3d
    translation_node: int
    root_displacements: wp.array[wp.vec3d]


@wp.func
def reference_origin(motion: MotionWorkspace, world: int) -> wp.vec3d:
    """Restore the world origin of the recursive reference frame.

    Args:
        motion: Composed motion with closure targets.
        world: Local world index.

    Returns:
        World position of the reference point used for spatial columns.
    """
    origin = motion.mount_position
    node = motion.translation_node
    if node > 0:
        parent = int(motion.steps[node, traversal.PARENT])
        origin += (
            motion.poses[world, parent].rotation * motion.root_displacements[world]
        )
    return origin


@wp.func
def spatial_vector(angular: wp.vec3d, linear: wp.vec3d) -> Vec6d:
    """Pack angular and linear components.

    Args:
        angular: Angular vector.
        linear: Linear vector.

    Returns:
        Angular first spatial vector.
    """
    return Vec6d(angular[0], angular[1], angular[2], linear[0], linear[1], linear[2])


@wp.func
def transport(frame: Motion, value: Vec6d) -> Vec6d:
    """Apply the spatial adjoint from a local frame to the reference origin.

    Args:
        frame: Pose relative to the traversal origin.
        value: Local screw.

    Returns:
        Screw about the reference origin in world axes.
    """
    angular = frame.rotation * angular_part(value)
    return spatial_vector(
        angular, frame.rotation * linear_part(value) + wp.cross(frame.position, angular)
    )


@wp.func
def compose_velocity_and_bias_acceleration(
    base: Motion, local_velocity: Vec6d, local_bias_acceleration: Vec6d
) -> tuple[Vec6d, Vec6d]:
    """Transport a relative twist and its bias acceleration into the reference frame.

    Args:
        base: Parent motion in the reference frame.
        local_velocity: Relative spatial twist in parent axes.
        local_bias_acceleration: Relative twist rate at zero generalized acceleration.

    Returns:
        Child spatial velocity and bias acceleration about the reference origin.
    """
    relative_velocity = transport(base, local_velocity)
    bias_acceleration = (
        base.bias_acceleration
        + transport(base, local_bias_acceleration)
        + se3._ad_action(base.velocity, relative_velocity)
    )
    return base.velocity + relative_velocity, bias_acceleration


@wp.func
def point_column(value: Vec6d, position: wp.vec3d) -> Vec6d:
    """Shift a spatial column to a moving point.

    Args:
        value: World screw at the origin.
        position: Point in world axes.

    Returns:
        Angular and linear velocity at the point.
    """
    return spatial_vector(
        angular_part(value),
        linear_part(value) + wp.cross(angular_part(value), position),
    )


@wp.func
def active_columns(motion_workspace: MotionWorkspace, node: int) -> tuple[int, int]:
    """Read the active coordinate range of a relative motion.

    Args:
        motion_workspace: Parent ordered increments.
        node: Motion index.

    Returns:
        First index and exclusive upper limit.
    """
    start = int(motion_workspace.steps[node, traversal.START])
    stop = int(motion_workspace.steps[node, traversal.STOP])
    kind = int(motion_workspace.steps[node, traversal.KIND])
    if kind == traversal.FREE:
        stop = 6
    elif kind == traversal.PLANAR:
        stop = 3
    return start, stop


@wp.func
def eval_increment(
    motion_workspace: MotionWorkspace,
    packed_params: wp.array2d[wp.float64],
    local_world_id: int,
    offset: int,
    num_dofs: int,
    node: int,
    base: Motion,
    compute_columns: bool,
    compute_bias_acceleration: bool,
    independent: bool,
    reuse_poses_and_columns: bool = False,
) -> bool:
    """Evaluate one motion increment in its parent frame or in world axes.

    Args:
        motion_workspace: Motion descriptors and output buffers.
        packed_params: Physical inputs and state by world.
        local_world_id: Row in the model group.
        offset: Configuration start adjusted for floating coordinates.
        num_dofs: Width of the velocity vector.
        node: Destination in the traversal.
        base: Incoming motion, or identity for an independent increment.
        compute_columns: Evaluate the spatial Jacobian.
        compute_bias_acceleration: Propagate velocity and convective acceleration.
        independent: Write only local contributions without reading parent columns.
        reuse_poses_and_columns: Retain the poses and motion columns at the same configuration.

    Returns:
        Whether the supplied motion was valid.
    """
    steps = motion_workspace.steps
    parent = int(steps[node, traversal.PARENT])
    valid = bool(True)
    kind = int(steps[node, traversal.KIND])
    start = int(steps[node, traversal.START])
    stop = int(steps[node, traversal.STOP])
    is_planar = int(steps[node, traversal.IS_PLANAR]) == 1
    is_constant_strain = int(steps[node, traversal.IS_VARIABLE_STRAIN]) == 0
    xi = Vec6d()
    screw = Vec6d()
    samples = magnus.Samples()
    transform = wp.mat44d()
    if kind == traversal.FREE or kind == traversal.PLANAR:
        root_motion = Motion()
        position = wp.vec3d()
        shift = int(0)
        count = int(6)
        if kind == traversal.FREE:
            quat = wp.quatd(
                packed_params[local_world_id, offset - 1],
                packed_params[local_world_id, offset],
                packed_params[local_world_id, offset + 1],
                packed_params[local_world_id, offset + 2],
            )
            if not (wp.length(quat) > wp.float64(0.0)):
                valid = False
            root_motion.rotation = base.rotation * wp.quat_to_matrix(wp.normalize(quat))
            for k in range(3):
                position[k] = packed_params[local_world_id, offset + 3 + k]
        else:
            shift = 2
            count = 3
            base_angle = packed_params[local_world_id, offset]
            root_motion.rotation = base.rotation * so2.exp(base_angle)
            for k in range(2):
                position[k] = packed_params[local_world_id, offset + 1 + k]
        if node == motion_workspace.translation_node:
            # Shift the spatial reference point before transporting the columns.
            # The root still contributes every velocity and acceleration direction.
            if motion_workspace.root_displacements.shape[0] > 0:
                motion_workspace.root_displacements[local_world_id] = position
            position = wp.vec3d()
        root_motion.position = base.position + base.rotation * position
        if compute_columns:
            base_speed = Vec6d()
            limit = num_dofs
            if motion_workspace.recursive:
                limit = count
            for j in range(limit):
                col = Vec6d()
                if j < count:
                    col[shift + j] = wp.float64(1.0)
                    if compute_bias_acceleration:
                        base_speed[shift + j] = packed_params[
                            local_world_id, offset + num_dofs + j
                        ]
                motion_workspace.motion_columns[local_world_id, node, j] = transport(
                    base, point_column(col, -position)
                )
            if compute_bias_acceleration:
                root_motion.velocity = transport(
                    base, point_column(base_speed, -position)
                )
                root_motion.bias_acceleration = transport(
                    base,
                    spatial_vector(
                        wp.vec3d(),
                        -wp.cross(angular_part(base_speed), linear_part(base_speed)),
                    ),
                )
        motion_workspace.poses[local_world_id, node] = root_motion
        return valid
    if kind == traversal.FIXED:
        for a in range(4):
            for b in range(4):
                transform[a, b] = steps[node, traversal.POSE + 4 * a + b]
    else:
        if kind == traversal.BACKBONE:
            samples, ok = eval_link_motion(
                steps,
                motion_workspace.strain_basis,
                packed_params,
                local_world_id,
                node,
                offset,
                motion_workspace.reference_abscissas[local_world_id, node],
            )
            if not ok:
                valid = False
            if is_constant_strain:
                xi = samples.left * samples.length
            else:
                xi = magnus.increment(samples)
        else:
            screw = eval_joint_motion(
                packed_params, local_world_id, int(steps[node, traversal.FIELD]), kind
            )
            xi = screw * packed_params[local_world_id, offset + start]
        if not reuse_poses_and_columns:
            if is_planar:
                transform = se2.exp(wp.vec3d(xi[2], xi[3], xi[4]))
            else:
                transform = se3.exp(xi)
    current = Motion()
    if reuse_poses_and_columns:
        current = motion_workspace.poses[local_world_id, node]
    else:
        translation = wp.vec3d(transform[0, 3], transform[1, 3], transform[2, 3])
        if node == motion_workspace.translation_node:
            if motion_workspace.root_displacements.shape[0] > 0:
                motion_workspace.root_displacements[local_world_id] = translation
            translation = wp.vec3d()
        current.position = base.position + base.rotation * translation
        current.rotation = base.rotation * se3.rotation(transform)
    left_rate = Vec6d()
    right_rate = Vec6d()
    if compute_columns:
        planar_coefficients = wp.vec3d()
        spatial_coefficients = wp.vec4d()
        if is_planar:
            planar_coefficients = planar_left_jacobian_coefficients(
                xi[2], wp.float64(2.0)
            )
        elif kind == traversal.BACKBONE:
            spatial_coefficients = spatial_left_jacobian_coefficients(
                wp.dot(angular_part(xi), angular_part(xi))
            )
        lo = int(0)
        hi = num_dofs
        if motion_workspace.recursive or independent or reuse_poses_and_columns:
            lo = start
            hi = stop
        shift_col = int(0)
        if motion_workspace.recursive:
            shift_col = lo
        for j in range(lo, hi):
            col = Vec6d()
            if not motion_workspace.recursive and not independent:
                col = motion_workspace.motion_columns[local_world_id, parent, j]
            if j >= start and j < stop:
                local = screw
                if kind == traversal.BACKBONE:
                    left = Vec6d()
                    right = Vec6d()
                    length = packed_params[
                        local_world_id, int(steps[node, traversal.FIELD])
                    ]
                    left = strain_basis_column(
                        steps,
                        motion_workspace.strain_basis,
                        local_world_id,
                        length,
                        node,
                        j,
                        samples.first,
                        traversal.LEFT,
                    )
                    if not is_constant_strain:
                        right = strain_basis_column(
                            steps,
                            motion_workspace.strain_basis,
                            local_world_id,
                            length,
                            node,
                            j,
                            samples.second,
                            traversal.RIGHT,
                        )
                    if compute_bias_acceleration:
                        speed = packed_params[local_world_id, offset + num_dofs + j]
                        left_rate += left * speed
                        if not is_constant_strain:
                            right_rate += right * speed
                    if reuse_poses_and_columns:
                        continue
                    delta_xi = left * samples.length
                    if not is_constant_strain:
                        delta_xi = magnus.direction(samples, left, right)
                    if is_planar:
                        local = se2.left_jacobian_action(
                            xi, delta_xi, planar_coefficients
                        )
                    else:
                        local = se3.left_jacobian_action(
                            xi, delta_xi, spatial_coefficients
                        )
                col = col + transport(base, local)
            if not reuse_poses_and_columns:
                motion_workspace.motion_columns[local_world_id, node, j - shift_col] = (
                    col
                )
        if compute_bias_acceleration:
            local_velocity = Vec6d()
            local_bias_acceleration = Vec6d()
            if kind == traversal.BACKBONE:
                xi_dot = left_rate * samples.length
                xi_ddot = Vec6d()
                if not is_constant_strain:
                    xi_dot = magnus.direction(samples, left_rate, right_rate)
                    xi_ddot = se3._ad_action(left_rate, right_rate) * (
                        samples.length
                        * samples.length
                        * wp.float64(0.28867513459481287)
                    )
                if is_planar:
                    local_velocity = se2.left_jacobian_action(
                        xi, xi_dot, planar_coefficients
                    )
                    local_bias_acceleration = se2.spatial_acceleration(
                        xi, xi_dot, xi_ddot, planar_coefficients
                    )
                else:
                    local_velocity = se3.left_jacobian_action(
                        xi, xi_dot, spatial_coefficients
                    )
                    local_bias_acceleration = se3.spatial_acceleration(
                        xi, xi_dot, xi_ddot, spatial_coefficients
                    )
            elif kind != traversal.FIXED:
                local_velocity = (
                    screw * packed_params[local_world_id, offset + num_dofs + start]
                )
            composed_velocity, bias_acceleration = (
                compose_velocity_and_bias_acceleration(
                    base, local_velocity, local_bias_acceleration
                )
            )
            current.velocity = composed_velocity
            current.bias_acceleration = bias_acceleration
    motion_workspace.poses[local_world_id, node] = current
    return valid


@wp.func
def eval_frame_motion(
    motion_workspace: MotionWorkspace,
    packed_params: wp.array2d[wp.float64],
    local_world_id: int,
    offset: int,
    num_dofs: int,
    compute_columns: bool,
    compute_bias_acceleration: bool,
    reuse_poses_and_columns: bool = False,
) -> bool:
    """Propagate poses and velocity columns through the shared path.

    Args:
        motion_workspace: Increments and reusable motion buffers.
        packed_params: Physical inputs and state by world.
        local_world_id: Group row.
        offset: Configuration start.
        num_dofs: Generalized velocity width.
        compute_columns: Evaluate the spatial Jacobian.
        compute_bias_acceleration: Propagate velocity and convective acceleration.
        reuse_poses_and_columns: Recompute rates with retained poses and columns.

    Returns:
        Whether all increments were valid.
    """
    steps = motion_workspace.steps
    root = Motion()
    root.rotation = wp.diag(wp.vec3d(wp.float64(1.0)))
    motion_workspace.poses[local_world_id, 0] = root
    valid = bool(True)
    for j in range(num_dofs):
        if compute_columns and not motion_workspace.recursive:
            motion_workspace.motion_columns[local_world_id, 0, j] = Vec6d()
        if not wp.isfinite(packed_params[local_world_id, offset + j]):
            valid = False
    for node in range(1, steps.shape[0]):
        parent = int(steps[node, traversal.PARENT])
        ok = eval_increment(
            motion_workspace,
            packed_params,
            local_world_id,
            offset,
            num_dofs,
            node,
            motion_workspace.poses[local_world_id, parent],
            compute_columns,
            compute_bias_acceleration,
            False,
            reuse_poses_and_columns,
        )
        if not ok:
            valid = False
    return valid
