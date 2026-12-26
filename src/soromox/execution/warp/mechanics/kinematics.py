# ruff: noqa: UP018
"""Device functions for rod, revolute and attached frame kinematics."""

import warp as wp

from ...mechanics import layout
from ..common.lie_algebra.jacobian_coefficients import (
    spatial_left_jacobian_coefficients,
    spatial_left_jacobian_derivatives,
)
from ..common.se3 import (
    Vec6d,
    _exponential_transform,
    _left_action,
    _left_total_derivative_action,
)

Mat6 = wp.types.matrix(shape=(6, 6), dtype=wp.float64)


@wp.func
def angular_part(x: Vec6d) -> wp.vec3d:
    """Extract angular velocity.

    Args:
        x: Spatial velocity in angular then linear order.

    Returns:
        Angular part of the input.
    """
    return wp.vec3d(x[0], x[1], x[2])


@wp.func
def linear_part(x: Vec6d) -> wp.vec3d:
    """Extract linear velocity.

    Args:
        x: Spatial velocity in angular then linear order.

    Returns:
        Linear part of the input.
    """
    return wp.vec3d(x[3], x[4], x[5])


@wp.func
def column(A: Mat6, j: int) -> Vec6d:
    """Read one spatial Jacobian column.

    Args:
        A: Padded Jacobian.
        j: Column index.

    Returns:
        Spatial screw at the selected index.
    """
    return Vec6d(A[0, j], A[1, j], A[2, j], A[3, j], A[4, j], A[5, j])


@wp.func
def _rotation(T: wp.mat44d) -> wp.mat33d:
    """Read a rotation from a homogeneous transform.

    Args:
        T: Homogeneous transform.

    Returns:
        Upper left rotation matrix.
    """
    return wp.mat33d(
        T[0, 0], T[0, 1], T[0, 2], T[1, 0], T[1, 1], T[1, 2], T[2, 0], T[2, 1], T[2, 2]
    )


@wp.func
def rotate(axis: wp.vec3d, angle: wp.float64) -> wp.mat33d:
    """Rotate about a unit axis.

    Args:
        axis: Unit axis in the parent frame.
        angle: Rotation angle in radians.

    Returns:
        Relative rotation matrix.
    """
    xi = Vec6d()
    for i in range(3):
        xi[i] = axis[i] * angle
    return _rotation(_exponential_transform(xi))


@wp.struct
class Motion:
    R: wp.mat33d
    origin: wp.vec3d
    columns: Mat6
    rate: Vec6d


@wp.func
def rod_motion(xi: Vec6d, speed: Vec6d, s: wp.float64, active: wp.array[int]) -> Motion:
    """Differentiate the spatial exponential along the strain velocity.

    Args:
        xi: Reference strain plus active strain.
        speed: Strain rate.
        s: Material abscissa in meters.
        active: Indices of active strain components.

    Returns:
        Rod pose, spatial columns and convective rate at the abscissa.
    """
    m = Motion()
    z = xi * s
    dz = speed * s
    T = _exponential_transform(z)
    m.R = _rotation(T)
    m.origin = wp.vec3d(T[0, 3], T[1, 3], T[2, 3])
    angle_sq = wp.dot(angular_part(z), angular_part(z))
    coeff = spatial_left_jacobian_coefficients(angle_sq)
    direction = spatial_left_jacobian_derivatives(angle_sq) * (
        wp.float64(2.0) * wp.dot(angular_part(z), angular_part(dz))
    )
    m.rate = _left_total_derivative_action(z, dz, dz, Vec6d(), coeff, direction)
    J = Mat6()
    for j in range(active.shape[0]):
        e = Vec6d()
        e[active[j]] = s
        col = _left_action(z, e, coeff)
        for k in range(6):
            J[k, j] = col[k]
    m.columns = J
    return m


@wp.func
def arm_motion(
    p: wp.array2d[wp.float64], i: int, q: Vec6d, v: Vec6d, tip: wp.vec3d, depth: int
) -> Motion:
    """Express both revolute screws at the world origin.

    Args:
        p: Packed physical parameters.
        i: World row in this group.
        q: Joint angles.
        v: Joint velocities.
        tip: Elbow position in the first link frame.
        depth: Number of moving ancestors.

    Returns:
        Pose, spatial columns and convective rate for the requested link.
    """
    m = Motion()
    m.R = wp.diag(wp.vec3d(1.0, 1.0, 1.0))
    m.origin = wp.vec3d()
    m.rate = Vec6d()
    J = Mat6()
    if depth > 0:
        start = layout.FIRST_JOINT
        a = wp.vec3d(p[i, start], p[i, start + 1], p[i, start + 2])
        m.R = rotate(a, q[0])
        for k in range(3):
            J[k, 0] = a[k]
        if depth > 1:
            second = layout.SECOND_JOINT
            b = wp.vec3d(p[i, second], p[i, second + 1], p[i, second + 2])
            m.origin = m.R * tip
            axis = m.R * b
            linear = wp.cross(m.origin, axis)
            m.R = m.R * rotate(b, q[1])
            for j in range(3):
                J[j, 1] = axis[j]
                J[j + 3, 1] = linear[j]
            da = wp.cross(a, axis) * v[0] * v[1]
            dl = wp.cross(a, linear) * v[0] * v[1]
            m.rate = Vec6d(da[0], da[1], da[2], dl[0], dl[1], dl[2])
    m.columns = J
    return m


@wp.func
def frame_jacobian(columns: Mat6, position: wp.vec3d, n: int) -> Mat6:
    """Shift spatial velocity columns to a frame origin.

    Args:
        columns: Angular and linear screws at the world origin.
        position: Frame position in world coordinates.
        n: Number of active columns.

    Returns:
        Angular and point velocity Jacobian padded to six columns.
    """
    J = columns
    for j in range(n):
        col = column(J, j)
        velocity = linear_part(col) + wp.cross(angular_part(col), position)
        for a in range(3):
            J[3 + a, j] = velocity[a]
    return J


@wp.func
def frame_motion(
    p: wp.array2d[wp.float64],
    i: int,
    q: Vec6d,
    v: Vec6d,
    xi: Vec6d,
    speed: Vec6d,
    active: wp.array[int],
    tip: wp.vec3d,
    stations: wp.array3d[wp.float64],
    st: int,
    s: wp.float64,
) -> Motion:
    """Compose link motion with a site's fixed attachment transform.

    Args:
        p: Packed physical fields.
        i: World row within the group.
        q: Generalized coordinates.
        v: Generalized velocities.
        xi: Total rod strain.
        speed: Strain rate.
        active: Active strain indices, empty for a rigid arm.
        tip: Elbow position in the upper link.
        stations: Attachment records prepared by the workspace.
        st: Site index.
        s: Material abscissa in meters.

    Returns:
        Frame pose and spatial motion expressed about the world origin.
    """
    depth = int(stations[i, st, 0])
    m = Motion()
    if active.shape[0] > 0:
        m = rod_motion(xi, speed, s, active)
    else:
        m = arm_motion(p, i, q, v, tip, depth)
    origin = wp.vec3d(stations[i, st, 3], stations[i, st, 4], stations[i, st, 5])
    fixed = wp.mat33d()
    for a in range(3):
        for b in range(3):
            fixed[a, b] = stations[i, st, 6 + 3 * a + b]
    m.origin = m.origin + m.R * origin
    m.R = m.R * fixed
    return m
