# ruff: noqa: UP018
"""Propagate spatial motion over serial increments of arbitrary width."""

import warp as wp

from ...mechanics import serial as s
from ..math.lie_algebra import se2, se3, so2
from ..math.lie_algebra.jacobian_coefficients import (
    planar_left_jacobian_coefficients,
    spatial_left_jacobian_coefficients,
    spatial_left_jacobian_derivatives,
)
from ..math.spatial import Vec6d, angular_part, linear_part
from . import magnus
from .joints import eval_joint_motion
from .links import eval_link_motion
from .strain import basis_column


@wp.struct
class Motion:
    """Pose and motion propagated along a traversal.

    Attributes:
        rotation: Rotation from the node frame to its reference frame.
        position: Node origin in reference axes, in meters.
        velocity: Spatial velocity with angular components first.
        bias: Spatial acceleration at zero generalized acceleration.
    """

    rotation: wp.mat33d
    position: wp.vec3d
    velocity: Vec6d
    bias: Vec6d


@wp.struct
class Path:
    """Device traversal shared by the dense and recursive evaluations.

    Attributes:
        steps: Parent indices, motion kinds and local coordinate slices.
        coordinates: Material locations for each shared or world specific row.
        components: Strain component index per reduced coordinate.
        targets: Output node indices in query order.
        poses: Writable motion records by world and node.
        columns: Spatial velocity columns by world, node and coordinate.
        recursive: Whether to retain relative columns for force recursion.
    """

    steps: wp.array2d[wp.float64]
    coordinates: wp.array2d[wp.float64]
    components: wp.array[int]
    targets: wp.array[int]
    poses: wp.array2d[Motion]
    columns: wp.array3d[Vec6d]
    recursive: bool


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
    """Apply the spatial adjoint from a local frame to the world origin.

    Args:
        frame: World pose.
        value: Local screw.

    Returns:
        World screw at the origin.
    """
    angular = frame.rotation * angular_part(value)
    return spatial_vector(
        angular, frame.rotation * linear_part(value) + wp.cross(frame.position, angular)
    )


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
def active_columns(path: Path, node: int) -> tuple[int, int]:
    """Read the active coordinate range of a relative motion.

    Args:
        path: Parent ordered increments.
        node: Motion index.

    Returns:
        First index and exclusive upper limit.
    """
    start = int(path.steps[node, s.START])
    stop = int(path.steps[node, s.STOP])
    kind = int(path.steps[node, s.KIND])
    if kind == s.FREE:
        stop = 6
    elif kind == s.PLANAR:
        stop = 3
    return start, stop


@wp.func
def eval_increment(
    path: Path,
    packed_params: wp.array2d[wp.float64],
    local_world_id: int,
    offset: int,
    num_dofs: int,
    node: int,
    base: Motion,
    compute_columns: bool,
    compute_bias: bool,
    independent: bool,
) -> bool:
    """Evaluate one motion increment in its parent frame or in world axes.

    Args:
        path: Motion descriptors and output buffers.
        packed_params: Physical inputs and state by world.
        local_world_id: Row in the model group.
        offset: Configuration start adjusted for floating coordinates.
        num_dofs: Width of the velocity vector.
        node: Destination in the traversal.
        base: Incoming motion, or identity for an independent increment.
        compute_columns: Evaluate the spatial Jacobian.
        compute_bias: Propagate velocity and convective acceleration.
        independent: Write only local contributions without reading parent columns.

    Returns:
        Whether the supplied motion was valid.
    """
    steps = path.steps
    parent = int(steps[node, s.PARENT])
    valid = bool(True)
    kind = int(steps[node, s.KIND])
    start = int(steps[node, s.START])
    stop = int(steps[node, s.STOP])
    xy = int(steps[node, s.XY]) == 1
    constant = int(steps[node, s.DEGREE]) == 0
    xi = Vec6d()
    screw = Vec6d()
    samples = magnus.Samples()
    transform = wp.mat44d()
    if kind == s.FREE or kind == s.PLANAR:
        root_motion = Motion()
        position = wp.vec3d()
        shift = int(0)
        count = int(6)
        if kind == s.FREE:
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
        root_motion.position = base.position + base.rotation * position
        if compute_columns:
            base_speed = Vec6d()
            limit = num_dofs
            if path.recursive:
                limit = count
            for j in range(limit):
                col = Vec6d()
                if j < count:
                    col[shift + j] = wp.float64(1.0)
                    base_speed[shift + j] = packed_params[
                        local_world_id, offset + num_dofs + j
                    ]
                path.columns[local_world_id, node, j] = transport(
                    base, point_column(col, -position)
                )
            root_motion.velocity = transport(base, point_column(base_speed, -position))
            root_motion.bias = transport(
                base,
                spatial_vector(
                    wp.vec3d(),
                    -wp.cross(angular_part(base_speed), linear_part(base_speed)),
                ),
            )
        path.poses[local_world_id, node] = root_motion
        return valid
    if kind == s.FIXED:
        for a in range(4):
            for b in range(4):
                transform[a, b] = steps[node, s.POSE + 4 * a + b]
    else:
        if kind == s.BACKBONE:
            samples, ok = eval_link_motion(
                steps,
                path.components,
                packed_params,
                local_world_id,
                node,
                offset,
                path.coordinates[local_world_id, node],
            )
            if not ok:
                valid = False
            if constant:
                xi = samples.left * samples.length
            else:
                xi = magnus.increment(samples)
        else:
            screw = eval_joint_motion(
                packed_params, local_world_id, int(steps[node, s.FIELD]), kind
            )
            xi = screw * packed_params[local_world_id, offset + start]
        if xy:
            transform = se2.exp(wp.vec3d(xi[2], xi[3], xi[4]))
        else:
            transform = se3.exp(xi)
    current = Motion()
    current.position = base.position + base.rotation * wp.vec3d(
        transform[0, 3], transform[1, 3], transform[2, 3]
    )
    current.rotation = base.rotation * se3.rotation(transform)
    left_rate = Vec6d()
    right_rate = Vec6d()
    if compute_columns:
        planar_coeff = wp.vec3d()
        coeff = wp.vec4d()
        if xy:
            planar_coeff = planar_left_jacobian_coefficients(xi[2], wp.float64(2.0))
        elif kind == s.BACKBONE:
            coeff = spatial_left_jacobian_coefficients(
                wp.dot(angular_part(xi), angular_part(xi))
            )
        lo = int(0)
        hi = num_dofs
        if path.recursive or independent:
            lo = start
            hi = stop
        shift_col = int(0)
        if path.recursive:
            shift_col = lo
        for j in range(lo, hi):
            col = Vec6d()
            if not path.recursive and not independent:
                col = path.columns[local_world_id, parent, j]
            if j >= start and j < stop:
                local = screw
                if kind == s.BACKBONE:
                    left = Vec6d()
                    right = Vec6d()
                    if constant:
                        left[path.components[j]] = wp.float64(1.0)
                    else:
                        left = basis_column(
                            steps, path.components, node, j, samples.first
                        )
                        right = basis_column(
                            steps, path.components, node, j, samples.second
                        )
                    if compute_bias:
                        speed = packed_params[local_world_id, offset + num_dofs + j]
                        left_rate += left * speed
                        if not constant:
                            right_rate += right * speed
                    delta = left * samples.length
                    if not constant:
                        delta = magnus.direction(samples, left, right)
                    if xy:
                        local = se2.tangent(xi, delta, planar_coeff)
                    else:
                        local = se3.left_jacobian_action(xi, delta, coeff)
                col = col + transport(base, local)
            path.columns[local_world_id, node, j - shift_col] = col
        if compute_bias:
            local_velocity = Vec6d()
            local_bias = Vec6d()
            if kind == s.BACKBONE:
                xi_dot = left_rate * samples.length
                xi_ddot = Vec6d()
                if not constant:
                    xi_dot = magnus.direction(samples, left_rate, right_rate)
                    xi_ddot = se3._ad_action(left_rate, right_rate) * (
                        samples.length
                        * samples.length
                        * wp.float64(0.28867513459481287)
                    )
                if xy:
                    local_velocity = se2.tangent(xi, xi_dot, planar_coeff)
                    local_bias = se2.bias(xi, xi_dot, xi_ddot, planar_coeff)
                else:
                    derivative = spatial_left_jacobian_derivatives(
                        wp.dot(angular_part(xi), angular_part(xi))
                    ) * (
                        wp.float64(2.0) * wp.dot(angular_part(xi), angular_part(xi_dot))
                    )
                    local_velocity = se3.left_jacobian_action(xi, xi_dot, coeff)
                    local_bias = se3.left_jacobian_derivative_action(
                        xi, xi_dot, xi_dot, xi_ddot, coeff, derivative
                    )
            elif kind != s.FIXED:
                local_velocity = (
                    screw * packed_params[local_world_id, offset + num_dofs + start]
                )
            relative = transport(base, local_velocity)
            current.velocity = base.velocity + relative
            current.bias = (
                base.bias
                + transport(base, local_bias)
                + se3._ad_action(base.velocity, relative)
            )
    path.poses[local_world_id, node] = current
    return valid


@wp.func
def eval_frame_motion(
    path: Path,
    packed_params: wp.array2d[wp.float64],
    local_world_id: int,
    offset: int,
    num_dofs: int,
    compute_columns: bool,
    compute_bias: bool,
) -> bool:
    """Propagate poses and velocity columns through the shared path.

    Args:
        path: Increments and reusable motion buffers.
        packed_params: Physical inputs and state by world.
        local_world_id: Group row.
        offset: Configuration start.
        num_dofs: Generalized velocity width.
        compute_columns: Evaluate the spatial Jacobian.
        compute_bias: Propagate velocity and convective acceleration.

    Returns:
        Whether all increments were valid.
    """
    steps = path.steps
    root = Motion()
    root.rotation = wp.diag(wp.vec3d(wp.float64(1.0)))
    path.poses[local_world_id, 0] = root
    valid = bool(True)
    for j in range(num_dofs):
        if compute_columns and not path.recursive:
            path.columns[local_world_id, 0, j] = Vec6d()
        if not wp.isfinite(packed_params[local_world_id, offset + j]):
            valid = False
    for node in range(1, steps.shape[0]):
        parent = int(steps[node, s.PARENT])
        ok = eval_increment(
            path,
            packed_params,
            local_world_id,
            offset,
            num_dofs,
            node,
            path.poses[local_world_id, parent],
            compute_columns,
            compute_bias,
            False,
        )
        if not ok:
            valid = False
    return valid
