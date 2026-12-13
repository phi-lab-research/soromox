"""One CPU thread per PCS chain, using the same local operators as CUDA."""

import warp as wp

from ..common.floating_base import _spatial_root_jacobian_entry
from ..common.se3 import Vec6d, _ad_action
from ..common.so2 import _rotation_transpose_entry
from ..common.spatial import momentum_wrench


@wp.kernel(enable_backward=False)
def serial_chain(
    adjoint: wp.array2d[wp.float64],
    tangent: wp.array2d[wp.float64],
    local_velocity: wp.array2d[wp.float64],
    local_bias: wp.array2d[wp.float64],
    indices: wp.array2d[wp.int32],
    scales: wp.array2d[wp.float64],
    ends: wp.array[wp.int32],
    masses: wp.array2d[wp.float64],
    gravity: wp.array[wp.float64],
    base: int,
    joint_q: wp.array2d[wp.float64],
    joint_qd: wp.array2d[wp.float64],
    parent: wp.array2d[wp.float64],
    child: wp.array2d[wp.float64],
    inertia: wp.array3d[wp.float64],
    bias: wp.array2d[wp.float64],
    force: wp.array2d[wp.float64],
):
    """Integrate local operators without the lane exchanges used by the CUDA chain.

    Args:
        adjoint: Inverse adjoints to quadrature points and tips.
        tangent: Transported strain tangents.
        local_velocity: Local body velocities.
        local_bias: Local tangent derivative actions.
        indices: Active strain columns per segment.
        scales: Coordinate scales.
        ends: Cumulative active internal columns.
        masses: Weighted diagonal or full inertias.
        gravity: Base gravity for a fixed mount or world gravity for a free base.
        base: Number of floating velocities, zero for a fixed mount.
        joint_q: Full configurations.
        joint_qd: Generalized velocities.
        parent: Segment entrance Jacobians.
        child: Sample Jacobians.
        inertia: Generalized inertia matrices.
        bias: Velocity bias forces.
        force: Generalized gravity forces.

    Returns:
        None. Writes the three dynamics terms for each rod.
    """
    e = wp.tid()
    d = adjoint.shape[1]
    # Embed planar twists as (0, 0, omega, vx, vy, 0) for the spatial actions.
    offset = 2 if d == 3 else 0
    n = joint_qd.shape[1]
    segments = indices.shape[0]
    points = adjoint.shape[0] // (d * segments * joint_q.shape[0])
    weights = masses.shape[0] // segments
    start = e * d
    velocity = Vec6d()
    acceleration = Vec6d()
    g = Vec6d()
    for i in range(n):
        bias[e, i] = wp.float64(0.0)
        force[e, i] = wp.float64(0.0)
        for j in range(n):
            inertia[e, i, j] = wp.float64(0.0)
    for i in range(d):
        if base == 0:
            g[offset + i] = gravity[i]
        for j in range(n):
            value = wp.float64(0.0)
            if j < base:
                if d == 6:
                    value = _spatial_root_jacobian_entry(joint_q, e, i, j)
                elif i == 0 and j == 0:
                    value = wp.float64(1.0)
                elif i > 0 and j > 0:
                    value = _rotation_transpose_entry(joint_q[e, 0], i - 1, j - 1)
                velocity[offset + i] += value * joint_qd[e, j]
                g[offset + i] += value * gravity[j]
            parent[start + i, j] = value
    omega = wp.vec3d(velocity[0], velocity[1], velocity[2])
    linear = wp.vec3d(velocity[3], velocity[4], velocity[5])
    correction = -wp.cross(omega, linear)
    for i in range(3):
        acceleration[3 + i] = correction[i]
    for segment in range(segments):
        active = base + ends[segment]
        for point in range(points):
            row = ((e * segments + segment) * points + point) * d
            transported = Vec6d()
            local = Vec6d()
            a = Vec6d()
            gravity_body = Vec6d()
            for i in range(d):
                local[offset + i] = local_velocity[row + i, 0]
                a[offset + i] = local_bias[row + i, 0]
                for j in range(d):
                    t = adjoint[row + i, j]
                    transported[offset + i] += t * velocity[offset + j]
                    a[offset + i] += t * acceleration[offset + j]
                    gravity_body[offset + i] += t * g[offset + j]
                for col in range(active):
                    entry = wp.float64(0.0)
                    for k in range(d):
                        entry += adjoint[row + i, k] * parent[start + k, col]
                    child[start + i, col] = entry
                for k in range(d):
                    index = indices[segment, k]
                    if index >= 0:
                        child[start + i, base + index] += (
                            tangent[row + i, k] * scales[segment, k]
                        )
            v = transported + local
            a = a - _ad_action(local, transported)
            if point < weights:
                item = segment * weights + point
                momentum = Vec6d()
                wrench = Vec6d()
                weight = Vec6d()
                for i in range(d):
                    for j in range(d):
                        mass = wp.float64(0.0)
                        if masses.shape[1] == d:
                            if i == j:
                                mass = masses[item, i]
                        else:
                            mass = masses[item, i * d + j]
                        momentum[offset + i] += mass * v[offset + j]
                        wrench[offset + i] += mass * a[offset + j]
                        weight[offset + i] += mass * gravity_body[offset + j]
                wrench += momentum_wrench(v, momentum)
                for col in range(active):
                    for i in range(d):
                        x = child[start + i, col]
                        bias[e, col] += x * wrench[offset + i]
                        force[e, col] -= x * weight[offset + i]
                        weighted = x * masses[item, i]
                        if masses.shape[1] != d:
                            weighted = wp.float64(0.0)
                            for k in range(d):
                                weighted += (
                                    masses[item, i * d + k] * child[start + k, col]
                                )
                        for j in range(col + 1):
                            inertia[e, j, col] += child[start + i, j] * weighted
            if point == points - 1:
                velocity = v
                acceleration = a
                g = gravity_body
                for i in range(d):
                    for j in range(active):
                        parent[start + i, j] = child[start + i, j]
    for i in range(n):
        for j in range(i):
            inertia[e, i, j] = inertia[e, j, i]
