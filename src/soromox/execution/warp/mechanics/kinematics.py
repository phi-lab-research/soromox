# ruff: noqa: UP018
"""Propagate spatial motion over serial increments of arbitrary width."""

import warp as wp

from ...mechanics import serial as s
from ..math.lie_algebra import se3, so2
from ..math.lie_algebra.jacobian_coefficients import (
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
    rotation: wp.mat33d
    position: wp.vec3d
    velocity: Vec6d
    bias: Vec6d


@wp.struct
class Path:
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
        base = path.poses[local_world_id, parent]
        kind = int(steps[node, s.KIND])
        start = int(steps[node, s.START])
        stop = int(steps[node, s.STOP])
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
                root_motion.rotation = base.rotation * wp.quat_to_matrix(
                    wp.normalize(quat)
                )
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
                root_motion.velocity = transport(
                    base, point_column(base_speed, -position)
                )
                root_motion.bias = transport(
                    base,
                    spatial_vector(
                        wp.vec3d(),
                        -wp.cross(angular_part(base_speed), linear_part(base_speed)),
                    ),
                )
            path.poses[local_world_id, node] = root_motion
            continue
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
                xi = magnus.increment(samples)
            else:
                screw = eval_joint_motion(
                    packed_params, local_world_id, int(steps[node, s.FIELD]), kind
                )
                xi = screw * packed_params[local_world_id, offset + start]
            transform = se3.exp(xi)
        current = Motion()
        current.position = base.position + base.rotation * wp.vec3d(
            transform[0, 3], transform[1, 3], transform[2, 3]
        )
        current.rotation = base.rotation * se3.rotation(transform)
        left_rate = Vec6d()
        right_rate = Vec6d()
        if compute_columns:
            coeff = spatial_left_jacobian_coefficients(
                wp.dot(angular_part(xi), angular_part(xi))
            )
            lo = int(0)
            hi = num_dofs
            if path.recursive:
                lo = start
                hi = stop
            for j in range(lo, hi):
                col = Vec6d()
                if not path.recursive:
                    col = path.columns[local_world_id, parent, j]
                if j >= start and j < stop:
                    local = screw
                    if kind == s.BACKBONE:
                        left = basis_column(
                            steps, path.components, node, j, samples.first
                        )
                        right = basis_column(
                            steps, path.components, node, j, samples.second
                        )
                        if compute_bias:
                            speed = packed_params[local_world_id, offset + num_dofs + j]
                            left_rate += left * speed
                            right_rate += right * speed
                        local = se3.left_jacobian_action(
                            xi, magnus.direction(samples, left, right), coeff
                        )
                    col = col + transport(base, local)
                path.columns[local_world_id, node, j - lo] = col
            if compute_bias:
                local_velocity = Vec6d()
                local_bias = Vec6d()
                if kind == s.BACKBONE:
                    xi_dot = magnus.direction(samples, left_rate, right_rate)
                    xi_ddot = se3._ad_action(left_rate, right_rate) * (
                        samples.length
                        * samples.length
                        * wp.float64(0.28867513459481287)
                    )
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
