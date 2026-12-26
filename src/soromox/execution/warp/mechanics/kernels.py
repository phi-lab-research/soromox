# ruff: noqa: UP018
"""Small fixed base systems using the shared double precision Warp SE(3) operators."""

from typing import Any

import warp as wp

from ...mechanics import OPERATIONS
from ...status import StatusCode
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

wp.set_module_options({"enable_backward": False})
_FORWARD_KINEMATICS = wp.constant(OPERATIONS.index("forward_kinematics") + 1)
_JACOBIAN = wp.constant(OPERATIONS.index("jacobian") + 1)
_INERTIA_MATRIX = wp.constant(OPERATIONS.index("inertia_matrix") + 1)
_CORIOLIS_FORCE = wp.constant(OPERATIONS.index("coriolis_force") + 1)
_GRAVITY_FORCE = wp.constant(OPERATIONS.index("gravity_force") + 1)
_PASSIVE_FORCE = wp.constant(OPERATIONS.index("passive_force") + 1)
_FORWARD_DYNAMICS = wp.constant(OPERATIONS.index("forward_dynamics") + 1)
_INVERSE_DYNAMICS = wp.constant(OPERATIONS.index("inverse_dynamics") + 1)
_DYNAMICS_TERMS = wp.constant(OPERATIONS.index("dynamics_terms") + 1)
_INVALID_INPUT = wp.constant(int(StatusCode.INVALID_INPUT))
_SINGULAR = wp.constant(int(StatusCode.SINGULAR))

Mat6 = wp.types.matrix(shape=(6, 6), dtype=wp.float64)


@wp.kernel
def pack(
    source: wp.array[Any],
    width: int,
    start: int,
    shared: bool,
    rows: wp.array[int],
    use_global: bool,
    target: wp.array2d[wp.float64],
):
    """Copy a physical field into the workspace, broadcasting singleton rows.

    Args:
        source: Contiguous flattened input.
        width: Scalars per source row.
        start: First destination column.
        shared: Use source row zero for every world.
        rows: Global world IDs of this group.
        use_global: Gather the source by global ID instead of local row.
        target: Packed double precision inputs for this group.
    """
    i, j = wp.tid()
    r = i
    if use_global:
        r = rows[i]
    if shared:
        r = 0
    target[i, start + j] = wp.float64(source[r * width + j])


@wp.func
def _angular(x: Vec6d) -> wp.vec3d:
    return wp.vec3d(x[0], x[1], x[2])


@wp.func
def _linear(x: Vec6d) -> wp.vec3d:
    return wp.vec3d(x[3], x[4], x[5])


@wp.func
def _column(A: Mat6, j: int) -> Vec6d:
    return Vec6d(A[0, j], A[1, j], A[2, j], A[3, j], A[4, j], A[5, j])


@wp.func
def _rotation(T: wp.mat44d) -> wp.mat33d:
    return wp.mat33d(
        T[0, 0], T[0, 1], T[0, 2], T[1, 0], T[1, 1], T[1, 2], T[2, 0], T[2, 1], T[2, 2]
    )


@wp.func
def _rotate(axis: wp.vec3d, angle: wp.float64) -> wp.mat33d:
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
def _rod(xi: Vec6d, speed: Vec6d, s: wp.float64, active: wp.array[int]) -> Motion:
    """Differentiate the spatial exponential along the actual strain velocity."""
    m = Motion()
    z = xi * s
    dz = speed * s
    T = _exponential_transform(z)
    m.R = _rotation(T)
    m.origin = wp.vec3d(T[0, 3], T[1, 3], T[2, 3])
    angle_sq = wp.dot(_angular(z), _angular(z))
    coeff = spatial_left_jacobian_coefficients(angle_sq)
    direction = spatial_left_jacobian_derivatives(angle_sq) * (
        wp.float64(2.0) * wp.dot(_angular(z), _angular(dz))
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
def _arm(
    p: wp.array2d[wp.float64], i: int, q: Vec6d, v: Vec6d, tip: wp.vec3d, depth: int
) -> Motion:
    """Express both revolute screws at the world origin."""
    m = Motion()
    m.R = wp.diag(wp.vec3d(1.0, 1.0, 1.0))
    m.origin = wp.vec3d()
    m.rate = Vec6d()
    J = Mat6()
    if depth > 0:
        a = wp.vec3d(p[i, 3], p[i, 4], p[i, 5])
        m.R = _rotate(a, q[0])
        for k in range(3):
            J[k, 0] = a[k]
        if depth > 1:
            b = wp.vec3d(p[i, 10], p[i, 11], p[i, 12])
            m.origin = m.R * tip
            axis = m.R * b
            linear = wp.cross(m.origin, axis)
            m.R = m.R * _rotate(b, q[1])
            for j in range(3):
                J[j, 1] = axis[j]
                J[j + 3, 1] = linear[j]
            da = wp.cross(a, axis) * v[0] * v[1]
            dl = wp.cross(a, linear) * v[0] * v[1]
            m.rate = Vec6d(da[0], da[1], da[2], dl[0], dl[1], dl[2])
    m.columns = J
    return m


@wp.func
def _solve(M: Mat6, b: Vec6d, n: int) -> Vec6d:
    """Cholesky solve for up to six coordinates with a NaN singularity marker."""
    L = Mat6()
    x = Vec6d()
    for i in range(n):
        t = b[i]
        for j in range(i + 1):
            d = M[i, j]
            for k in range(j):
                d -= L[i, k] * L[j, k]
            if i == j:
                if d <= wp.float64(0.0):
                    x[0] = wp.float64(wp.nan)
                    return x
                L[i, i] = wp.sqrt(d)
            else:
                L[i, j] = d / L[j, j]
                t -= L[i, j] * x[j]
        x[i] = t / L[i, i]
    for ii in range(n):
        i = n - ii - 1
        t = x[i]
        for j in range(i + 1, n):
            t -= L[j, i] * x[j]
        x[i] = t / L[i, i]
    return x


@wp.kernel
def evaluate(
    p: wp.array2d[wp.float64],
    offset: int,
    n: int,
    active: wp.array[int],
    tip: wp.vec3d,
    stations: wp.array3d[wp.float64],
    coupled: wp.array2d[wp.float64],
    op: int,
    result: wp.array2d[wp.float64],
    codes: wp.array[int],
):
    """Assemble one independent system per thread using resolved physical sites.

    Args:
        p: Packed rows from mechanics.fields, followed by q, v and load or acceleration.
        offset: Index of the first configuration column.
        n: Active velocity dimension, at most six.
        active: Strain component indices, empty for the rigid arm.
        tip: Elbow position in the upper link frame.
        stations: Frame depth, coordinate, fraction flag, translation, rotation,
            body data offset and quadrature weight for every sample.
        coupled: Joint preload, stiffness and damping matrices in row order.
        op: Mechanical operation ID shared by both backends.
        result: Flattened output for each world in this group.
        codes: Group failure codes for the current operation.

    Returns:
        None. Thread i writes row i of result and codes. The combined row
        contains the flattened inertia matrix, then Cv, G and P in order.

    """
    i = wp.tid()
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    rod = active.shape[0] > 0
    return_terms = op == _DYNAMICS_TERMS
    inverse = op == _INVERSE_DYNAMICS
    combined = return_terms or inverse or op == _FORWARD_DYNAMICS
    need_inertia = combined or op == _INERTIA_MATRIX
    need_coriolis = combined or op == _CORIOLIS_FORCE
    need_gravity = combined or op == _GRAVITY_FORCE
    need_passive = combined or op == _PASSIVE_FORCE
    failed = int(0)
    q = Vec6d()
    v = Vec6d()
    operand = Vec6d()
    xi = Vec6d()
    speed = Vec6d()
    M = Mat6()
    gravity = Vec6d()
    coriolis = Vec6d()
    passive = Vec6d()
    g = wp.vec3d(p[i, 0], p[i, 1], p[i, 2])
    for j in range(n):
        q[j] = p[i, offset + j]
        v[j] = p[i, offset + n + j]
        operand[j] = p[i, offset + 2 * n + j]
        if not wp.isfinite(q[j]):
            failed = _INVALID_INPUT
    if op > _JACOBIAN:
        for j in range(p.shape[1]):
            if not wp.isfinite(p[i, j]):
                failed = _INVALID_INPUT
    density = wp.float64(0.0)
    local_tensor = wp.mat33d()
    if rod:
        L = p[i, 3]
        if zero >= L:
            failed = _INVALID_INPUT
        for k in range(6):
            xi[k] = p[i, 10 + k]
        delta = Vec6d()
        for j in range(n):
            k = active[j]
            xi[k] += q[j]
            speed[k] = v[j]
            delta[k] = q[j]
        if op > _JACOBIAN:
            rho = p[i, 4]
            h = p[i, 5]
            w = p[i, 6]
            E = p[i, 7]
            nu = p[i, 8]
            if (
                rho < zero
                or h <= zero
                or w <= zero
                or zero >= E
                or nu <= -one
                or nu >= wp.float64(0.5)
            ):
                failed = _INVALID_INPUT
            area = h * w
            density = rho * area
            iy = area * w * w / wp.float64(12.0)
            iz = area * h * h / wp.float64(12.0)
            R = _rotate(wp.vec3d(1.0, 0.0, 0.0), p[i, 9])
            local_tensor = (
                R * wp.diag(wp.vec3d(iy + iz, iy, iz) * rho) * wp.transpose(R)
            )
            if need_passive:
                t = wp.min(h, w) * wp.float64(0.5)
                perimeter = wp.float64(2.0) * (h + w - wp.float64(2.0) * t)
                mid = (h - t) * (w - t)
                torsion = wp.float64(
                    4.0
                ) * mid * mid * t / perimeter + perimeter * t * t * t / wp.float64(3.0)
                G = E / (wp.float64(2.0) * (one + nu))
                angular = (
                    R
                    * wp.diag(wp.vec3d(G * torsion, E * iy, E * iz))
                    * wp.transpose(R)
                    * _angular(delta)
                )
                shear = G * wp.float64(5.0) / wp.float64(6.0)
                linear = wp.diag(wp.vec3d(E, shear, shear)) * _linear(delta) * area
                restoring = Vec6d(
                    angular[0], angular[1], angular[2], linear[0], linear[1], linear[2]
                )
                for j in range(n):
                    passive[j] = L * restoring[active[j]]
    else:
        for j in range(2):
            start = 3 + j * 7
            axis = wp.vec3d(p[i, start], p[i, start + 1], p[i, start + 2])
            if wp.abs(wp.length(axis) - one) > wp.float64(1.0e-5):
                failed = _INVALID_INPUT
            M[j, j] = p[i, start + 6]
            if need_passive:
                passive[j] = (
                    p[i, start + 4] * (q[j] - p[i, start + 3])
                    + p[i, start + 5] * v[j]
                    - coupled[j, 0]
                )
                for k in range(2):
                    passive[j] += coupled[j, k + 1] * q[k] + coupled[j, k + 3] * v[k]
    for st in range(stations.shape[1]):
        depth = int(stations[i, st, 0])
        s = stations[i, st, 1]
        if rod and stations[i, st, 2] > zero:
            s *= p[i, 3]
        if rod and (s < zero or s > p[i, 3]):
            failed = _INVALID_INPUT
        if op == _PASSIVE_FORCE:
            continue
        m = Motion()
        if rod:
            m = _rod(xi, speed, s, active)
        else:
            m = _arm(p, i, q, v, tip, depth)
        origin = wp.vec3d(stations[i, st, 3], stations[i, st, 4], stations[i, st, 5])
        fixed = wp.mat33d()
        for a in range(3):
            for b in range(3):
                fixed[a, b] = stations[i, st, 6 + 3 * a + b]
        rot = m.R * fixed
        pos = m.origin + m.R * origin
        mass = wp.float64(0.0)
        tensor = wp.mat33d()
        if op > _JACOBIAN:
            base = int(stations[i, st, 15])
            if base < 0:
                ds = p[i, 3] * stations[i, st, 16]
                mass = density * ds
                tensor = local_tensor * ds
            else:
                mass = p[i, base]
                if mass < zero:
                    failed = _INVALID_INPUT
                pos += rot * wp.vec3d(p[i, base + 1], p[i, base + 2], p[i, base + 3])
                for a in range(3):
                    for b in range(3):
                        tensor[a, b] = p[i, base + 4 + a * 3 + b]
        if op == _FORWARD_KINEMATICS:
            for a in range(4):
                for b in range(4):
                    val = wp.float64(0.0)
                    if a < 3 and b < 3:
                        val = rot[a, b]
                    elif a < 3:
                        val = pos[a]
                    elif b == 3:
                        val = one
                    result[i, 16 * st + 4 * a + b] = val
        else:
            J = m.columns
            for j in range(n):
                col = _column(J, j)
                lin = _linear(col) + wp.cross(_angular(col), pos)
                for a in range(3):
                    J[3 + a, j] = lin[a]
            if op == _JACOBIAN:
                for j in range(n):
                    for k in range(6):
                        result[i, (6 * st + k) * n + j] = J[k, j]
            else:
                inertia_world = wp.mat33d()
                moment = wp.vec3d()
                accel = wp.vec3d()
                if need_inertia or need_coriolis:
                    inertia_world = rot * tensor * wp.transpose(rot)
                if need_coriolis:
                    velocity = J * v
                    omega = _angular(velocity)
                    alpha = _angular(m.rate)
                    accel = (
                        _linear(m.rate)
                        + wp.cross(alpha, pos)
                        + wp.cross(omega, _linear(velocity))
                    )
                    moment = inertia_world * alpha + wp.cross(
                        omega, inertia_world * omega
                    )
                for a in range(n):
                    ca = _column(J, a)
                    linear_a = _linear(ca)
                    angular_a = _angular(ca)
                    if need_gravity:
                        gravity[a] -= mass * wp.dot(linear_a, g)
                    if need_coriolis:
                        coriolis[a] += mass * wp.dot(linear_a, accel) + wp.dot(
                            angular_a, moment
                        )
                    if need_inertia:
                        for b in range(n):
                            cb = _column(J, b)
                            M[a, b] += mass * wp.dot(linear_a, _linear(cb)) + wp.dot(
                                angular_a, inertia_world * _angular(cb)
                            )
    if op == _INERTIA_MATRIX or return_terms:
        for a in range(n):
            for b in range(n):
                result[i, n * a + b] = M[a, b]
            if return_terms:
                result[i, n * n + a] = coriolis[a]
                result[i, n * n + n + a] = gravity[a]
                result[i, n * n + 2 * n + a] = passive[a]
    elif op != _FORWARD_KINEMATICS and op != _JACOBIAN:
        load = coriolis
        if op == _GRAVITY_FORCE:
            load = gravity
        elif op == _PASSIVE_FORCE:
            load = passive
        elif inverse:
            load = M * operand + coriolis + gravity + passive
        elif op == _FORWARD_DYNAMICS:
            load = _solve(M, operand - coriolis - gravity - passive, n)
            if failed == 0 and not wp.isfinite(load[0]):
                failed = _SINGULAR
        for j in range(n):
            result[i, j] = load[j]
    for j in range(result.shape[1]):
        if failed == 0 and not wp.isfinite(result[i, j]):
            failed = _INVALID_INPUT
    codes[i] = failed
    if failed != 0:
        for j in range(result.shape[1]):
            result[i, j] = wp.float64(wp.nan)


@wp.kernel
def scatter_codes(rows: wp.array[int], codes: wp.array[int], output: wp.array[int]):
    """Restore caller world order after a model batch.

    Args:
        rows: Global IDs in group order.
        codes: One diagnostic code per group row.
        output: Destination in caller world order.
    """
    i = wp.tid()
    output[rows[i]] = codes[i]


@wp.kernel
def narrow(source: wp.array2d[wp.float64], target: wp.array2d[wp.float32]):
    """Write a result in the requested single precision storage.

    Args:
        source: Double precision results in group order.
        target: Single precision destination with matching shape.
    """
    i, j = wp.tid()
    target[i, j] = wp.float32(source[i, j])
