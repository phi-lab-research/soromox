# ruff: noqa: UP018
"""Device functions for rod, revolute and attached frame kinematics."""

import warp as wp

from ...mechanics import layout
from ..math.lie_algebra import se3, so3
from ..math.lie_algebra.jacobian_coefficients import (
    spatial_left_jacobian_coefficients,
    spatial_left_jacobian_derivatives,
)
from ..math.spatial import Mat6, Vec6d, angular_part, column, linear_part


@wp.struct
class Motion:
    rotation: wp.mat33d
    origin: wp.vec3d
    columns: Mat6
    convective_acceleration: Vec6d


@wp.func
def eval_rod_motion(
    xi: Vec6d, xi_dot: Vec6d, s: wp.float64, strain_indices: wp.array[int]
) -> Motion:
    """Differentiate the spatial exponential along the strain velocity.

    Args:
        xi: Reference strain plus active strain.
        xi_dot: Strain rate.
        s: Material abscissa in meters.
        strain_indices: Indices of active strain components.

    Returns:
        Rod pose, spatial columns and convective rate at the abscissa.
    """
    m = Motion()
    z = xi * s
    dz = xi_dot * s
    T = se3.exp(z)
    m.rotation = se3.rotation(T)
    m.origin = wp.vec3d(T[0, 3], T[1, 3], T[2, 3])
    angle_sq = wp.dot(angular_part(z), angular_part(z))
    coeff = spatial_left_jacobian_coefficients(angle_sq)
    direction = spatial_left_jacobian_derivatives(angle_sq) * (
        wp.float64(2.0) * wp.dot(angular_part(z), angular_part(dz))
    )
    m.convective_acceleration = se3.left_jacobian_derivative_action(
        z, dz, dz, Vec6d(), coeff, direction
    )
    J = Mat6()
    for j in range(strain_indices.shape[0]):
        e = Vec6d()
        e[strain_indices[j]] = s
        col = se3.left_jacobian_action(z, e, coeff)
        for k in range(6):
            J[k, j] = col[k]
    m.columns = J
    return m


@wp.func
def eval_two_revolute_joint_motion(
    packed_params: wp.array2d[wp.float64],
    local_world_id: int,
    q: Vec6d,
    v: Vec6d,
    second_joint_position: wp.vec3d,
    joint_depth: int,
) -> Motion:
    """Evaluate motion along a rigid serial chain with two revolute joints.

    Express both joint screws at the world origin.

    Args:
        packed_params: Packed physical parameters.
        local_world_id: World row in this group.
        q: Joint angles.
        v: Joint velocities.
        second_joint_position: Position of the second joint in the parent link frame, in meters.
        joint_depth: Number of moving ancestors.

    Returns:
        Pose, spatial columns and convective rate for the requested link.
    """
    m = Motion()
    m.rotation = wp.diag(wp.vec3d(1.0, 1.0, 1.0))
    m.origin = wp.vec3d()
    m.convective_acceleration = Vec6d()
    J = Mat6()
    if joint_depth > 0:
        start = layout.FIRST_JOINT
        a = wp.vec3d(
            packed_params[local_world_id, start],
            packed_params[local_world_id, start + 1],
            packed_params[local_world_id, start + 2],
        )
        m.rotation = so3.exp(a * q[0])
        for k in range(3):
            J[k, 0] = a[k]
        if joint_depth > 1:
            second = layout.SECOND_JOINT
            b = wp.vec3d(
                packed_params[local_world_id, second],
                packed_params[local_world_id, second + 1],
                packed_params[local_world_id, second + 2],
            )
            m.origin = m.rotation * second_joint_position
            axis = m.rotation * b
            linear = wp.cross(m.origin, axis)
            m.rotation = m.rotation * so3.exp(b * q[1])
            for j in range(3):
                J[j, 1] = axis[j]
                J[j + 3, 1] = linear[j]
            da = wp.cross(a, axis) * v[0] * v[1]
            dl = wp.cross(a, linear) * v[0] * v[1]
            m.convective_acceleration = Vec6d(da[0], da[1], da[2], dl[0], dl[1], dl[2])
    m.columns = J
    return m


@wp.func
def frame_jacobian(columns: Mat6, position: wp.vec3d, num_dofs: int) -> Mat6:
    """Shift spatial velocity columns to a frame origin.

    Args:
        columns: Angular and linear screws at the world origin.
        position: Frame position in world coordinates.
        num_dofs: Number of active columns.

    Returns:
        Angular and point velocity Jacobian padded to six columns.
    """
    J = columns
    for j in range(num_dofs):
        col = column(J, j)
        velocity = linear_part(col) + wp.cross(angular_part(col), position)
        for a in range(3):
            J[3 + a, j] = velocity[a]
    return J


@wp.func
def eval_frame_motion(
    packed_params: wp.array2d[wp.float64],
    local_world_id: int,
    q: Vec6d,
    v: Vec6d,
    xi: Vec6d,
    xi_dot: Vec6d,
    strain_indices: wp.array[int],
    second_joint_position: wp.vec3d,
    sites: wp.array3d[wp.float64],
    site_index: int,
    s: wp.float64,
) -> Motion:
    """Compose link motion with a site's fixed attachment transform.

    Args:
        packed_params: Packed physical fields.
        local_world_id: World row within the group.
        q: Generalized coordinates.
        v: Generalized velocities.
        xi: Total rod strain.
        xi_dot: Strain rate.
        strain_indices: Active strain indices, empty for a rigid serial chain.
        second_joint_position: Position of the second joint in the parent link frame, in meters.
        sites: Attachment records prepared by the workspace.
        site_index: Site index.
        s: Material abscissa in meters.

    Returns:
        Frame pose and spatial motion expressed about the world origin.
    """
    joint_depth = int(sites[local_world_id, site_index, 0])
    m = Motion()
    if strain_indices.shape[0] > 0:
        m = eval_rod_motion(xi, xi_dot, s, strain_indices)
    else:
        m = eval_two_revolute_joint_motion(
            packed_params, local_world_id, q, v, second_joint_position, joint_depth
        )
    origin = wp.vec3d(
        sites[local_world_id, site_index, 3],
        sites[local_world_id, site_index, 4],
        sites[local_world_id, site_index, 5],
    )
    fixed = wp.mat33d()
    for a in range(3):
        for b in range(3):
            fixed[a, b] = sites[local_world_id, site_index, 6 + 3 * a + b]
    m.origin = m.origin + m.rotation * origin
    m.rotation = m.rotation * fixed
    return m
