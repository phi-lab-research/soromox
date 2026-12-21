"""Forward variation of sampled world poses and their geometric Jacobians."""

import warp as wp

from .jets import (
    J,
    Model,
    Spatial,
    accumulate,
    add,
    bracket,
    component,
    field,
    increment,
    model_data,
    scale,
    seeded,
    transport,
)
from .samples import _unscaled_column

wp.set_module_options({"enable_backward": False, "max_unroll": 1})


@wp.struct
class Samples:
    sample_segments: wp.array[wp.int32]
    sample_cells: wp.array[wp.int32]
    sample_fractions: wp.array[wp.float64]
    base_transform: wp.array2d[wp.float64]
    integration_points: wp.array2d[wp.float64]
    magnus_points: wp.array[wp.float64]
    basis_type_index: wp.array[wp.int32]
    basis_active_params: wp.array2d[wp.float64]
    basis_order_params: wp.array2d[wp.float64]
    scale_rotations_array: wp.array[wp.int32]


@wp.func
def _point(
    m: Model,
    d: Samples,
    q: wp.array2d[J.scalar],
    e: int,
    s: int,
    z: wp.float64,
    col: int,
):
    """Evaluate a basis at a partial cell's quadrature point."""
    x, b = Spatial(), Spatial()
    base = 6 if m.floating else 0
    offset = 7 if m.floating else 0
    if m.strain.kinds.shape[0] > 0:
        for t in range(m.strain.kinds.shape[1]):
            if m.strain.kinds[s, t] != 0:
                a, rate, bias, gradient = field(
                    m.strain, s, z, t, col, m.link_local_to_global, q, q, e, base
                )
                for r in range(6):
                    w = J.constant(m.strain.weights[s, t, r])
                    if r < 3 and m.strain.angular_scaling != 0:
                        w = w / m.segment_lengths[s]
                    x = accumulate(x, r, a * w)
                    b = accumulate(b, r, gradient * w)
    else:
        for local in range(m.link_local_to_global.shape[1]):
            i = m.link_local_to_global[s, local]
            r = m.link_basis_rows[s, local]
            if i >= 0 and r >= 0:
                value = _unscaled_column(
                    d.basis_type_index,
                    d.basis_active_params,
                    d.basis_order_params,
                    m.link_basis_rows,
                    s,
                    local,
                    z,
                )
                scaled = J.constant(value)
                if r < 3 and d.scale_rotations_array[0] != 0:
                    scaled = scaled / m.segment_lengths[s]
                x = accumulate(x, r, q[e, offset + i] * scaled)
                if base + i == col:
                    b = accumulate(b, r, scaled)
    return x, b


@wp.func
def _partial(m: Model, d: Samples, q: wp.array2d[J.scalar], e: int, p: int, col: int):
    s, c = d.sample_segments[p], d.sample_cells[p]
    start = d.integration_points[s, c]
    width = d.sample_fractions[p] - start
    h = m.segment_lengths[s] * width
    x, b = _point(m, d, q, e, s, start + d.magnus_points[0] * width, col)
    y, g = _point(m, d, q, e, s, start + d.magnus_points[1] * width, col)
    for r in range(6):
        x = accumulate(x, r, J.constant(m.link_reference_z1[s * m.cells + c, r]))
        y = accumulate(y, r, J.constant(m.link_reference_z2[s * m.cells + c, r]))
    if m.link_constant_strain[s] != 0:
        return scale(x, h), scale(b, h)
    k = wp.sqrt(wp.float64(3.0)) * h * h / wp.float64(12.0)
    a = h * wp.float64(0.5)
    return add(scale(add(x, y), a), scale(bracket(x, y), k)), add(
        scale(add(b, g), a), scale(add(bracket(x, g), bracket(b, y)), k)
    )


@wp.kernel
def _sample(
    m: Model,
    d: Samples,
    q: wp.array2d[J.scalar],
    poses: wp.array4d[wp.float64],
    jac: wp.array4d[wp.float64],
    dp: wp.array4d[wp.float64],
    dj: wp.array4d[wp.float64],
):
    """Transport a body column to a sample, rotating the result into world axes."""
    e, p, col = wp.tid()
    root = wp.mat33d()
    for r in range(3):
        for j in range(3):
            root[r, j] = d.base_transform[r, j]
    rot = J.constant_quat(wp.quat_from_matrix(root))
    pos = J.constant_vec3(
        wp.vec3d(d.base_transform[0, 3], d.base_transform[1, 3], d.base_transform[2, 3])
    )
    origin = J.constant_vec3(wp.vec3d())
    if m.floating:
        base = wp.normalize(J.make_quat(q[e, 0], q[e, 1], q[e, 2], q[e, 3]))
        origin = J.make_vec3(q[e, 4], q[e, 5], q[e, 6])
        pos = origin + wp.quat_rotate(base, pos)
        rot = base * rot
    y = Spatial()
    last = d.sample_segments[p] * (m.cells + 1) + d.sample_cells[p] + 1
    for node in range(last + 1):
        s = node // (m.cells + 1)
        cell = node % (m.cells + 1) - 1
        x, b = Spatial(), Spatial()
        if node == last:
            x, b = _partial(m, d, q, e, p, col)
        else:
            x, rate, bias, b = increment(m, s, cell, col, q, q, e)
        rot = rot * J.exp_map(x.w)
        # The right Jacobian applied to pure translation gives the shift
        # in child axes. The same transport advances a body Jacobian column.
        shift, unused = transport(
            x,
            Spatial(),
            Spatial(Spatial().w, x.u),
            Spatial(),
            Spatial(),
            Spatial(),
            False,
        )
        pos = pos + wp.quat_rotate(rot, shift.u)
        y, unused2 = transport(x, Spatial(), b, Spatial(), y, Spatial(), False)
    result = Spatial(wp.quat_rotate(rot, y.w), wp.quat_rotate(rot, y.u))
    if m.floating and col < 6:
        axis = accumulate(Spatial(), col, J.constant(wp.float64(1.0)))
        result = Spatial(axis.w, axis.u + wp.cross(axis.w, pos - origin))
    for r in range(6):
        entry = component(result, r)
        jac[e, p, r, col] = entry.value
        dj[e, p, r, col] = entry.grad[0]
    if col == 0:
        for j in range(4):
            column = pos
            if j < 3:
                unit = wp.vec3d()
                unit[j] = wp.float64(1.0)
                column = wp.quat_rotate(rot, unit)
            for r in range(3):
                value = column[r]
                poses[e, p, r, j] = value.value
                dp[e, p, r, j] = value.grad[0]
            poses[e, p, 3, j] = wp.float64(int(j == 3))
            dp[e, p, 3, j] = wp.float64(0.0)


def evaluate(sampler, q, dq, outputs, dots, parameters):
    """Bind fixed material locations and launch one thread per sample column."""
    m = model_data(sampler.dynamics, parameters)
    d = Samples()
    for name in Samples.vars:
        setattr(
            d,
            name,
            sampler.constants[name]
            if name in sampler.constants
            else getattr(sampler, name),
        )
    wp.launch(
        _sample,
        (q.shape[0], sampler.num_samples, sampler.dynamics.velocities),
        [m, d, seeded(q, dq), *outputs, *dots],
        device=q.device,
    )
