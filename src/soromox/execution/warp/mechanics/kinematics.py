# ruff: noqa: UP018
"""Propagate spatial motion over parent-relative increments of arbitrary width."""

import warp as wp

from ...mechanics import traversal
from ..math.lie_algebra import se2, se3, so2, so3
from ..math.lie_algebra.jacobian_coefficients import (
    planar_left_jacobian_coefficients,
    spatial_left_jacobian_coefficients,
)
from ..math.spatial import (
    Vec6d,
    angular_part,
    linear_part,
    planar_components,
    spatial_components,
)
from . import magnus
from .joints import eval_joint_motion
from .links import eval_link_motion
from .motion import (
    MotionWorkspace,
    PlanarMotion,
    SpatialMotion,
    StrainIncrement,
    compose,
    compose_velocity_and_bias_acceleration,
    load_column,
    load_motion,
    point_column,
    spatial_vector,
    store_column,
    store_motion,
    transport,
)
from .strain_basis import strain_basis_column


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
def sample_strain_column(
    motion: MotionWorkspace,
    packed: wp.array2d[wp.float64],
    world: int,
    node: int,
    column: int,
    samples: magnus.Samples,
    constant: bool,
) -> tuple[Vec6d, Vec6d]:
    """Evaluate the input direction at the strain quadrature points.

    Args:
        motion: Shared basis and traversal descriptors.
        packed: Per-world parameters and state.
        world: Local world index.
        node: Backbone step.
        column: Generalized velocity index.
        samples: Clipped material interval.
        constant: Whether one strain sample suffices.

    Returns:
        Left and right directions with zero for an unused right sample.
    """
    steps = motion.steps
    length = packed[world, int(steps[node, traversal.FIELD])]
    left = strain_basis_column(
        steps,
        motion.strain_basis,
        world,
        length,
        node,
        column,
        samples.first,
        traversal.LEFT,
    )
    right = Vec6d()
    if not constant:
        right = strain_basis_column(
            steps,
            motion.strain_basis,
            world,
            length,
            node,
            column,
            samples.second,
            traversal.RIGHT,
        )
    return left, right


@wp.func
def planar_velocity_column(
    samples: magnus.Samples,
    xi: wp.vec3d,
    left: Vec6d,
    right: Vec6d,
    constant: bool,
    coefficients: wp.vec3d,
) -> wp.vec3d:
    """Map a strain direction into a planar velocity column.

    Args:
        samples: Strain data for the interval.
        xi: Planar exponential coordinates.
        left: First strain direction.
        right: Second strain direction.
        constant: Use one strain value.
        coefficients: Planar left Jacobian coefficients.

    Returns:
        Angular z and linear xy velocity about the parent origin.
    """
    delta = planar_components(left) * samples.length
    if not constant:
        delta = magnus.increment_direction(
            samples.length,
            planar_components(samples.left),
            planar_components(samples.right),
            planar_components(left),
            planar_components(right),
        )
    return se2.left_jacobian_action(xi, delta, coefficients)


@wp.func
def strain_increment_velocity_column(
    samples: magnus.Samples,
    xi: Vec6d,
    left: Vec6d,
    right: Vec6d,
    constant: bool,
    planar: bool,
    planar_coefficients: wp.vec3d,
    spatial_coefficients: wp.vec4d,
) -> Vec6d:
    """Map one local strain direction through the exponential.

    Args:
        samples: Shared interval data.
        xi: Exponential coordinates.
        left: First strain direction.
        right: Second strain direction.
        constant: Use one strain value.
        planar: Use planar kinematics.
        planar_coefficients: Planar left Jacobian coefficients.
        spatial_coefficients: Spatial left Jacobian coefficients.

    Returns:
        Velocity column in parent axes.
    """
    if planar:
        return spatial_components(
            planar_velocity_column(
                samples,
                planar_components(xi),
                left,
                right,
                constant,
                planar_coefficients,
            )
        )
    delta = left * samples.length
    if not constant:
        delta = magnus.increment_direction(
            samples.length, samples.left, samples.right, left, right
        )
    return se3.left_jacobian_action(xi, delta, spatial_coefficients)


@wp.func
def _planar_rates(
    samples: magnus.Samples,
    xi: wp.vec3d,
    left_strain_rate: Vec6d,
    right_strain_rate: Vec6d,
    constant: bool,
    coefficients: wp.vec3d,
) -> tuple[wp.vec3d, wp.vec3d]:
    """Compute local rates for planar increments in any mechanism.

    Args:
        samples: Strains and physical span.
        xi: Planar exponential coordinates.
        left_strain_rate: Strain rate at the first sample.
        right_strain_rate: Strain rate at the second sample.
        constant: Use a single strain for this interval.
        coefficients: Coefficients of the planar left Jacobian.

    Returns:
        Local velocity and bias acceleration in angular z and linear xy order.
    """
    left = planar_components(left_strain_rate)
    rate = left * samples.length
    second = wp.vec3d()
    if not constant:
        rate, second = magnus.increment_rates(
            samples.length,
            planar_components(samples.left),
            planar_components(samples.right),
            left,
            planar_components(right_strain_rate),
        )
    return se2.left_jacobian_action(xi, rate, coefficients), se2.spatial_acceleration(
        xi, rate, second, coefficients
    )


@wp.func
def eval_planar_increment(
    motion_workspace: MotionWorkspace,
    packed_params: wp.array2d[wp.float64],
    local_world_id: int,
    node: int,
    parent: int,
    num_dofs: int,
    samples: magnus.Samples,
    left_strain_rate: Vec6d,
    right_strain_rate: Vec6d,
    compute_jacobian_columns: bool,
    compute_bias_acceleration: bool,
    local_motion_only: bool,
    reuse_poses_and_columns: bool,
) -> bool:
    """Propagate a fixed mount or a planar rod increment.

    Args:
        motion_workspace: Traversal and motion buffers.
        packed_params: Physical parameters and states.
        local_world_id: Local world index.
        node: Destination node in the traversal.
        parent: Preceding node.
        num_dofs: Number of generalized velocities.
        samples: Strain values and interval length.
        left_strain_rate: First strain rate.
        right_strain_rate: Second strain rate.
        compute_jacobian_columns: Evaluate the planar velocity Jacobian.
        compute_bias_acceleration: Propagate velocities and convective acceleration.
        local_motion_only: Evaluate only local motion for later composition.
        reuse_poses_and_columns: Keep existing poses and columns at this configuration.

    Returns:
        Whether the rotation remains finite.
    """
    steps = motion_workspace.steps
    is_fixed = int(steps[node, traversal.KIND]) == traversal.FIXED
    is_constant_strain = int(steps[node, traversal.IS_VARIABLE_STRAIN]) == 0
    start = int(steps[node, traversal.START])
    stop = int(steps[node, traversal.STOP])
    base = PlanarMotion()
    base.rotation = wp.vec2d(wp.float64(1.0), wp.float64(0.0))
    if not local_motion_only:
        base = motion_workspace.planar_poses[local_world_id, parent]
    local = PlanarMotion()
    xi = wp.vec3d()
    coefficients = wp.vec3d()
    if is_fixed:
        local.rotation = wp.vec2d(
            steps[node, traversal.POSE], steps[node, traversal.POSE + 4]
        )
        local.position = wp.vec2d(
            steps[node, traversal.POSE + 3], steps[node, traversal.POSE + 7]
        )
    else:
        xi = planar_components(samples.left) * samples.length
        if not is_constant_strain:
            xi = magnus.increment(
                samples.length,
                planar_components(samples.left),
                planar_components(samples.right),
            )
        if not reuse_poses_and_columns:
            pose = se2.exp_pose(xi)
            local.rotation = wp.vec2d(wp.cos(pose[0]), wp.sin(pose[0]))
            local.position = wp.vec2d(pose[1], pose[2])
        if compute_jacobian_columns:
            coefficients = planar_left_jacobian_coefficients(xi[0], wp.float64(2.0))
            if compute_bias_acceleration:
                velocity, bias = _planar_rates(
                    samples,
                    xi,
                    left_strain_rate,
                    right_strain_rate,
                    is_constant_strain,
                    coefficients,
                )
                local.velocity = velocity
                local.bias_acceleration = bias
    current = local
    if not local_motion_only:
        current = compose(base, local, compute_bias_acceleration)
    if reuse_poses_and_columns:
        previous = motion_workspace.planar_poses[local_world_id, node]
        current.rotation = previous.rotation
        current.position = previous.position
    motion_workspace.planar_poses[local_world_id, node] = current
    if compute_jacobian_columns and not reuse_poses_and_columns:
        if local_motion_only and motion_workspace.strain_slots.shape[0] > 0:
            slot = motion_workspace.strain_slots[node]
            if slot >= 0:
                data = StrainIncrement()
                data.samples = samples
                data.xi = spatial_components(xi)
                data.coefficients = wp.vec4d(
                    coefficients[0], coefficients[1], coefficients[2], wp.float64(0.0)
                )
                motion_workspace.strain_increments[slot, local_world_id] = data
                return wp.isfinite(xi[0])
        lo = int(0)
        hi = num_dofs
        if motion_workspace.recursive or local_motion_only:
            lo = start
            hi = stop
        for j in range(lo, hi):
            column = wp.vec3d()
            if not local_motion_only and not motion_workspace.recursive:
                column = motion_workspace.planar_columns[local_world_id, parent, j]
            if j >= start and j < stop:
                first, last = sample_strain_column(
                    motion_workspace,
                    packed_params,
                    local_world_id,
                    node,
                    j,
                    samples,
                    is_constant_strain,
                )
                relative = planar_velocity_column(
                    samples, xi, first, last, is_constant_strain, coefficients
                )
                if local_motion_only:
                    column = relative
                else:
                    column += transport(base, relative)
            index = j
            if motion_workspace.recursive:
                index = j - start
            motion_workspace.planar_columns[local_world_id, node, index] = column
    return wp.isfinite(xi[0])


@wp.func
def eval_increment(
    motion_workspace: MotionWorkspace,
    packed_params: wp.array2d[wp.float64],
    local_world_id: int,
    offset: int,
    num_dofs: int,
    node: int,
    interval: int,
    base: SpatialMotion,
    compute_jacobian_columns: bool,
    compute_bias_acceleration: bool,
    local_motion_only: bool,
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
        interval: Source row for the parent and integration bounds.
        base: Incoming motion, or identity when evaluating only local motion.
        compute_jacobian_columns: Evaluate the spatial Jacobian.
        compute_bias_acceleration: Propagate velocity and convective acceleration.
        local_motion_only: Write only local contributions without reading parent columns.
        reuse_poses_and_columns: Retain the poses and motion columns at the same configuration.

    Returns:
        Whether the supplied motion was valid.
    """
    steps = motion_workspace.steps
    parent = int(steps[interval, traversal.PARENT])
    valid = bool(True)
    kind = int(steps[node, traversal.KIND])
    start = int(steps[node, traversal.START])
    stop = int(steps[node, traversal.STOP])
    is_planar = int(steps[node, traversal.IS_PLANAR]) == 1
    is_constant_strain = int(steps[node, traversal.IS_VARIABLE_STRAIN]) == 0
    xi = Vec6d()
    screw = Vec6d()
    samples = magnus.Samples()
    left_strain_rate = Vec6d()
    right_strain_rate = Vec6d()
    transform = wp.mat44d()
    if kind == traversal.FREE or kind == traversal.PLANAR:
        root_motion = SpatialMotion()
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
            root_motion.rotation = base.rotation * so3.from_planar_rotation(
                so2.exp(base_angle)
            )
            for k in range(2):
                position[k] = packed_params[local_world_id, offset + 1 + k]
        if node == motion_workspace.translation_node:
            # Shift the spatial reference point before transporting the columns.
            # The root still contributes every velocity and acceleration direction.
            if motion_workspace.root_displacements.shape[0] > 0:
                motion_workspace.root_displacements[local_world_id] = position
            position = wp.vec3d()
        root_motion.position = base.position + base.rotation * position
        if compute_jacobian_columns:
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
        store_motion(motion_workspace, local_world_id, node, root_motion)
        return valid
    use_planar_storage = motion_workspace.planar_poses.shape[0] > 0
    if kind == traversal.FIXED and not use_planar_storage:
        for a in range(4):
            for b in range(4):
                transform[a, b] = steps[node, traversal.POSE + 4 * a + b]
    elif kind != traversal.FIXED:
        if kind == traversal.BACKBONE:
            coordinate = motion_workspace.reference_abscissas[local_world_id, node]
            if interval != node:
                # Shared prefix rows store fractions. The requested endpoint is in meters.
                coordinate /= packed_params[
                    local_world_id, int(steps[node, traversal.FIELD])
                ]
            samples, left_strain_rate, right_strain_rate, ok = eval_link_motion(
                steps,
                motion_workspace.strain_basis,
                packed_params,
                local_world_id,
                interval,
                offset,
                coordinate,
                offset + num_dofs,
                compute_jacobian_columns and compute_bias_acceleration,
            )
            if not ok:
                valid = False
            if use_planar_storage:
                return (
                    eval_planar_increment(
                        motion_workspace,
                        packed_params,
                        local_world_id,
                        node,
                        parent,
                        num_dofs,
                        samples,
                        left_strain_rate,
                        right_strain_rate,
                        compute_jacobian_columns,
                        compute_bias_acceleration,
                        local_motion_only,
                        reuse_poses_and_columns,
                    )
                    and valid
                )
            if is_constant_strain:
                xi = samples.left * samples.length
            elif is_planar:
                xi = spatial_components(
                    magnus.increment(
                        samples.length,
                        planar_components(samples.left),
                        planar_components(samples.right),
                    )
                )
            else:
                xi = magnus.increment(samples.length, samples.left, samples.right)
        else:
            screw = eval_joint_motion(
                packed_params, local_world_id, int(steps[node, traversal.FIELD]), kind
            )
            xi = screw * packed_params[local_world_id, offset + start]
        if not reuse_poses_and_columns:
            if is_planar:
                transform = se3.from_planar_pose(se2.exp_pose(planar_components(xi)))
            else:
                transform = se3.exp(xi)
    if use_planar_storage:
        return eval_planar_increment(
            motion_workspace,
            packed_params,
            local_world_id,
            node,
            parent,
            num_dofs,
            samples,
            left_strain_rate,
            right_strain_rate,
            compute_jacobian_columns,
            compute_bias_acceleration,
            local_motion_only,
            reuse_poses_and_columns,
        )
    current = SpatialMotion()
    if reuse_poses_and_columns:
        current = load_motion(motion_workspace, local_world_id, node)
    else:
        translation = wp.vec3d(transform[0, 3], transform[1, 3], transform[2, 3])
        if node == motion_workspace.translation_node:
            if motion_workspace.root_displacements.shape[0] > 0:
                motion_workspace.root_displacements[local_world_id] = translation
            translation = wp.vec3d()
        current.position = base.position + base.rotation * translation
        current.rotation = base.rotation * se3.rotation(transform)
    if compute_jacobian_columns:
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
        parallel = False
        if local_motion_only and motion_workspace.strain_slots.shape[0] > 0:
            slot = motion_workspace.strain_slots[node]
            if slot >= 0:
                parallel = True
                data = StrainIncrement()
                data.samples = samples
                data.xi = xi
                data.coefficients = spatial_coefficients
                if is_planar:
                    data.coefficients = wp.vec4d(
                        planar_coefficients[0],
                        planar_coefficients[1],
                        planar_coefficients[2],
                        wp.float64(0.0),
                    )
                motion_workspace.strain_increments[slot, local_world_id] = data
        lo = int(0)
        hi = num_dofs
        if motion_workspace.recursive or local_motion_only or reuse_poses_and_columns:
            lo = start
            hi = stop
        shift_col = int(0)
        if motion_workspace.recursive:
            shift_col = lo
        if parallel or reuse_poses_and_columns:
            hi = lo
        for j in range(lo, hi):
            col = Vec6d()
            if not motion_workspace.recursive and not local_motion_only:
                col = load_column(motion_workspace, local_world_id, parent, j)
            if j >= start and j < stop:
                local = screw
                if kind == traversal.BACKBONE:
                    left, right = sample_strain_column(
                        motion_workspace,
                        packed_params,
                        local_world_id,
                        node,
                        j,
                        samples,
                        is_constant_strain,
                    )
                    local = strain_increment_velocity_column(
                        samples,
                        xi,
                        left,
                        right,
                        is_constant_strain,
                        is_planar,
                        planar_coefficients,
                        spatial_coefficients,
                    )
                col = col + transport(base, local)
            if not reuse_poses_and_columns:
                store_column(motion_workspace, local_world_id, node, j - shift_col, col)
        if compute_bias_acceleration:
            local_velocity = Vec6d()
            local_bias_acceleration = Vec6d()
            if kind == traversal.BACKBONE:
                if is_planar:
                    velocity, bias = _planar_rates(
                        samples,
                        planar_components(xi),
                        left_strain_rate,
                        right_strain_rate,
                        is_constant_strain,
                        planar_coefficients,
                    )
                    local_velocity = spatial_components(velocity)
                    local_bias_acceleration = spatial_components(bias)
                else:
                    xi_dot = left_strain_rate * samples.length
                    xi_ddot = Vec6d()
                    if not is_constant_strain:
                        xi_dot, xi_ddot = magnus.increment_rates(
                            samples.length,
                            samples.left,
                            samples.right,
                            left_strain_rate,
                            right_strain_rate,
                        )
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
    store_motion(motion_workspace, local_world_id, node, current)
    return valid


@wp.func
def eval_frame_motion(
    motion_workspace: MotionWorkspace,
    packed_params: wp.array2d[wp.float64],
    local_world_id: int,
    offset: int,
    num_dofs: int,
    compute_jacobian_columns: bool,
    compute_bias_acceleration: bool,
    reuse_poses_and_columns: bool = False,
    metric_grid_start: int = 0,
) -> bool:
    """Propagate poses and velocity columns through the shared path.

    Args:
        motion_workspace: Increments and reusable motion buffers.
        packed_params: Physical inputs and state by world.
        local_world_id: Group row.
        offset: Configuration start.
        num_dofs: Generalized velocity width.
        compute_jacobian_columns: Evaluate the spatial Jacobian.
        compute_bias_acceleration: Propagate velocity and convective acceleration.
        reuse_poses_and_columns: Recompute rates with retained poses and columns.
        metric_grid_start: First shared interval for metric frames, or zero.

    Returns:
        Whether all increments were valid.
    """
    steps = motion_workspace.steps
    root = SpatialMotion()
    root.rotation = wp.diag(wp.vec3d(wp.float64(1.0)))
    store_motion(motion_workspace, local_world_id, 0, root)
    valid = bool(True)
    for j in range(num_dofs):
        if compute_jacobian_columns and not motion_workspace.recursive:
            store_column(motion_workspace, local_world_id, 0, j, Vec6d())
        if not wp.isfinite(packed_params[local_world_id, offset + j]):
            valid = False
    for node in range(1, steps.shape[0]):
        interval = node
        if (
            metric_grid_start > 0
            and node >= metric_grid_start
            and steps[node, traversal.IS_ABSOLUTE_ABSCISSA] > wp.float64(0.0)
        ):
            length = packed_params[local_world_id, int(steps[node, traversal.FIELD])]
            fraction = (
                motion_workspace.reference_abscissas[local_world_id, node] / length
            )
            last = int(steps[node, traversal.PARENT])
            for candidate in range(metric_grid_start, last + 1):
                if fraction <= steps[candidate, traversal.UPPER]:
                    interval = candidate
                    break
        parent = int(steps[interval, traversal.PARENT])
        base = SpatialMotion()
        if motion_workspace.planar_poses.shape[0] == 0:
            base = load_motion(motion_workspace, local_world_id, parent)
        ok = eval_increment(
            motion_workspace,
            packed_params,
            local_world_id,
            offset,
            num_dofs,
            node,
            interval,
            base,
            compute_jacobian_columns,
            compute_bias_acceleration,
            False,
            reuse_poses_and_columns,
        )
        if not ok:
            valid = False
    return valid
