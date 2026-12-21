"""Directional spatial rod dynamics using FP64 Warp jets.

A spatial vector is two three-vector jets in angular, linear order. Each thread
transports one column of the body Jacobian through the same Magnus increments
as the ordinary evaluator. Two additional columns carry motion and gravity.
"""

from typing import Any

import warp as wp

from .basis import _basis_slot_value
from .strain import RodStrainData, profile

wp.set_module_options({"enable_backward": False, "max_unroll": 1})
J = wp.JetSpace(1, dtype=wp.float64)


@wp.struct
class Spatial:
    w: J.vec3
    u: J.vec3


@wp.struct
class Model:
    floating: bool
    cells: int
    points: int
    joint_basis: wp.array2d[wp.float64]
    joint_reference: wp.array2d[wp.float64]
    joint_local_to_global: wp.array2d[wp.int32]
    link_local_to_global: wp.array2d[wp.int32]
    link_basis_rows: wp.array2d[wp.int32]
    link_basis_z1_values: wp.array2d[J.scalar]
    link_basis_z2_values: wp.array2d[J.scalar]
    link_reference_z1: wp.array2d[wp.float64]
    link_reference_z2: wp.array2d[wp.float64]
    link_constant_strain: wp.array[wp.int32]
    segment_lengths: wp.array[J.scalar]
    cell_widths: wp.array[wp.float64]
    weighted_masses: wp.array2d[J.scalar]
    gravity: wp.array[wp.float64]
    strain: RodStrainData


@wp.func
def add(a: Spatial, b: Spatial):
    return Spatial(a.w + b.w, a.u + b.u)


@wp.func
def scale(a: Spatial, k: Any):
    return Spatial(a.w * k, a.u * k)


@wp.func
def bracket(a: Spatial, b: Spatial):
    return Spatial(wp.cross(a.w, b.w), wp.cross(a.w, b.u) + wp.cross(a.u, b.w))


@wp.func
def component(a: Spatial, row: int):
    if row < 3:
        return a.w[row]
    return a.u[row - 3]


@wp.func
def _entry(v: J.vec3, index: int, x: J.scalar):
    v[index] = v[index] + x
    return v


@wp.func
def accumulate(a: Spatial, row: int, x: J.scalar):
    if row < 3:
        return Spatial(_entry(a.w, row, x), a.u)
    return Spatial(a.w, _entry(a.u, row - 3, x))


@wp.func
def field(
    d: RodStrainData,
    s: int,
    z: wp.float64,
    t: int,
    col: int,
    mapping: wp.array2d[wp.int32],
    q: wp.array2d[J.scalar],
    v: wp.array2d[J.scalar],
    e: int,
    base: int,
):
    """Return strain, time derivative, bias and one coordinate derivative."""
    kind = d.kinds[s, t]
    i = mapping[s, d.coordinates[s, t, 0]] + base
    offset = int(base > 0)
    a, av = q[e, i + offset], v[e, i]
    zero = J.constant(wp.float64(0.0))
    gradient = zero
    if kind == 1:
        b0 = _basis_slot_value(d.basis[s, t, 0], z, d.basis[s, t, 1], d.basis[s, t, 2])
        if i == col:
            gradient = J.constant(b0)
        return a * b0, av * b0, zero, gradient
    j = mapping[s, d.coordinates[s, t, 1]] + base
    k = mapping[s, d.coordinates[s, t, 2]] + base
    b, c = q[e, j + offset], q[e, k + offset]
    bv, cv = v[e, j], v[e, k]
    distance = z - c
    rate = bv * distance - b * cv
    f, df, ddf = profile(kind, b * distance)
    if i == col:
        gradient += f
    if j == col:
        gradient += a * df * distance
    if k == col:
        gradient -= a * df * b
    bias = wp.float64(2.0) * df * (av * rate - a * bv * cv) + a * ddf * rate * rate
    return a * f, av * f + a * df * rate, bias, gradient


@wp.func
def sample(
    m: Model,
    s: int,
    item: int,
    node: int,
    col: int,
    q: wp.array2d[J.scalar],
    v: wp.array2d[J.scalar],
    e: int,
):
    """Sample a joint (node zero) or one of the two Magnus abscissae."""
    base = 6 if m.floating else 0
    offset = 7 if m.floating else 0
    x, xd, xdd, b = Spatial(), Spatial(), Spatial(), Spatial()
    for r in range(6):
        ref = m.joint_reference[s, r]
        if node == 1:
            ref = m.link_reference_z1[item, r]
        elif node == 2:
            ref = m.link_reference_z2[item, r]
        x = accumulate(x, r, J.constant(ref))
    if node != 0 and m.strain.kinds.shape[0] > 0:
        z = (
            m.strain.starts[s, item % m.cells]
            + (
                wp.float64(0.5)
                + wp.float64(2 * node - 3) * wp.sqrt(wp.float64(3.0)) / wp.float64(6.0)
            )
            * m.cell_widths[item]
        )
        for t in range(m.strain.kinds.shape[1]):
            if m.strain.kinds[s, t] != 0:
                a, av, ab, aj = field(
                    m.strain, s, z, t, col, m.link_local_to_global, q, v, e, base
                )
                for row in range(6):
                    weight = J.constant(m.strain.weights[s, t, row])
                    if row < 3 and m.strain.angular_scaling != 0:
                        weight = weight / m.segment_lengths[s]
                    x = accumulate(x, row, a * weight)
                    xd = accumulate(xd, row, av * weight)
                    xdd = accumulate(xdd, row, ab * weight)
                    b = accumulate(b, row, aj * weight)
    else:
        for local in range(m.link_local_to_global.shape[1]):
            i = m.link_local_to_global[s, local]
            if node == 0:
                i = m.joint_local_to_global[s, local]
            if i >= 0:
                for row in range(6):
                    value = J.constant(wp.float64(0.0))
                    if node == 0:
                        value = J.constant(m.joint_basis[s * 6 + row, local])
                    elif m.link_basis_rows[s, local] == row:
                        value = m.link_basis_z1_values[item, local]
                        if node == 2:
                            value = m.link_basis_z2_values[item, local]
                    x = accumulate(x, row, q[e, i + offset] * value)
                    xd = accumulate(xd, row, v[e, i + base] * value)
                    if i + base == col:
                        b = accumulate(b, row, value)
    return x, xd, xdd, b


@wp.func
def increment(
    m: Model,
    s: int,
    cell: int,
    col: int,
    q: wp.array2d[J.scalar],
    v: wp.array2d[J.scalar],
    e: int,
):
    """Evaluate the Magnus increment and its time and coordinate variations."""
    item = s * m.cells + cell
    if cell < 0:
        return sample(m, s, item, 0, col, q, v, e)
    x, xd, xdd, b = sample(m, s, item, 1, col, q, v, e)
    h = m.segment_lengths[s] * m.cell_widths[item]
    if m.link_constant_strain[s] != 0 and m.strain.kinds.shape[0] == 0:
        return scale(x, h), scale(xd, h), scale(xdd, h), scale(b, h)
    y, yd, ydd, c = sample(m, s, item, 2, col, q, v, e)
    a = h * wp.float64(0.5)
    k = wp.sqrt(wp.float64(3.0)) * h * h / wp.float64(12.0)
    xi = add(scale(add(x, y), a), scale(bracket(x, y), k))
    rate = add(scale(add(xd, yd), a), scale(add(bracket(xd, y), bracket(x, yd)), k))
    cross = add(
        add(bracket(xdd, y), bracket(x, ydd)), scale(bracket(xd, yd), wp.float64(2.0))
    )
    bias = add(scale(add(xdd, ydd), a), scale(cross, k))
    basis = add(scale(add(b, c), a), scale(add(bracket(b, y), bracket(x, c)), k))
    return xi, rate, bias, basis


@wp.func
def transport(
    x: Spatial,
    xd: Spatial,
    source: Spatial,
    acc: Spatial,
    y: Spatial,
    a: Spatial,
    motion: bool,
):
    """Integrate Y' = source - ad(x)Y and its time derivative on [0,1].

    Split rotations into pieces of at most half a radian. The Taylor recurrence
    avoids divisions by angle at a straight configuration. Translation enters
    the lower block only once in each power of ad(x).
    """
    count = 1 + int(wp.length(x.w.value) * wp.float64(2.0))
    result, bias = y, a
    for _piece in range(count):
        term = add(source, bracket(result, x))
        dterm = Spatial()
        if motion:
            dterm = add(acc, add(bracket(bias, x), bracket(result, xd)))
        for order in range(1, 20):
            factor = wp.float64(1.0) / wp.float64(order * count)
            term = scale(term, factor)
            result = add(result, term)
            if motion:
                dterm = scale(dterm, factor)
                bias = add(bias, dterm)
                dterm = add(bracket(dterm, x), bracket(term, xd))
            term = bracket(term, x)
    return result, bias


@wp.kernel
def seed(x: wp.array[wp.float64], dx: wp.array[wp.float64], out: wp.array[J.scalar]):
    i = wp.tid()
    if dx:
        out[i] = J.directional(x[i], dx[i])
    else:
        out[i] = J.constant(x[i])


@wp.kernel
def chain(
    m: Model,
    q: wp.array2d[J.scalar],
    v: wp.array2d[J.scalar],
    history: wp.array3d[Spatial],
):
    """Store body Jacobians, motion, bias and gravity at each mass point."""
    e, col = wp.tid()
    n = v.shape[1]
    motion = col == n
    y, a = Spatial(), Spatial()
    if col == n + 1:
        for r in range(6):
            y = accumulate(y, r, J.constant(m.gravity[r]))
    if m.floating:
        if motion:
            for r in range(6):
                y = accumulate(y, r, v[e, r])
        elif col < 6:
            y = accumulate(y, col, J.constant(wp.float64(1.0)))
        rot = wp.normalize(J.make_quat(q[e, 0], q[e, 1], q[e, 2], q[e, 3]))
        y = Spatial(wp.quat_rotate_inv(rot, y.w), wp.quat_rotate_inv(rot, y.u))
        if motion:
            a = Spatial(a.w, -wp.cross(y.w, y.u))
    for s in range(m.segment_lengths.shape[0]):
        for cell in range(-1, m.cells):
            x, xd, xdd, b = increment(m, s, cell, col, q, v, e)
            if motion:
                b = xd
            y, a = transport(x, xd, b, xdd, y, a, motion)
            if cell >= 0 and cell < m.points:
                item = s * m.points + cell
                history[e, item, col] = y
                if motion:
                    history[e, item, n + 2] = a


@wp.func
def mass(m: Model, item: int, y: Spatial):
    result = Spatial()
    for i in range(6):
        value = J.constant(wp.float64(0.0))
        if m.weighted_masses.shape[1] == 6:
            value = component(y, i) * m.weighted_masses[item, i]
        else:
            for j in range(6):
                value += component(y, j) * m.weighted_masses[item, i * 6 + j]
        result = accumulate(result, i, value)
    return result


@wp.kernel
def project(
    m: Model,
    h: wp.array3d[Spatial],
    matrix: wp.array3d[wp.float64],
    bias: wp.array2d[wp.float64],
    gravity: wp.array2d[wp.float64],
    dm: wp.array3d[wp.float64],
    db: wp.array2d[wp.float64],
    dg: wp.array2d[wp.float64],
):
    """Project inertia, convective wrench and signed gravity onto each column."""
    e, i, j = wp.tid()
    n = bias.shape[1]
    total = J.constant(wp.float64(0.0))
    for k in range(h.shape[1]):
        y = h[e, k, i]
        force = mass(m, k, h[e, k, j])
        if j == n:
            v = h[e, k, n]
            convective = Spatial(
                wp.cross(v.w, force.w) + wp.cross(v.u, force.u), wp.cross(v.w, force.u)
            )
            force = add(mass(m, k, h[e, k, n + 2]), convective)
        total += wp.dot(y.w, force.w) + wp.dot(y.u, force.u)
    if j == n:
        bias[e, i] = total.value
        db[e, i] = total.grad[0]
    elif j == n + 1:
        gravity[e, i] = -total.value
        dg[e, i] = -total.grad[0]
    else:
        matrix[e, i, j] = total.value
        dm[e, i, j] = total.grad[0]


def physical_operand(parameters, name, default):
    """Validate replacement buffers before the kernels use topology indices."""
    if parameters is None:
        return default
    x = getattr(parameters, name)
    if (
        not isinstance(x, wp.array)
        or x.dtype not in (wp.float64, J.scalar)
        or x.device != default.device
        or not x.is_contiguous
        or not (
            x.shape == default.shape
            or (name == "weighted_masses" and x.shape == (default.shape[0], 36))
        )
    ):
        raise ValueError(f"Incompatible {name} for this rod on {default.device}")
    return x


def model_data(recorder, parameters):
    """Bind immutable topology and the current physical arrays."""
    m = Model()
    m.floating, m.cells, m.points = recorder.floating, recorder.cells, recorder.points
    m.gravity, m.strain = recorder.gravity, recorder.strain
    arrays = recorder.arrays
    for name in Model.vars:
        if name in arrays:
            value = arrays[name]
            if name in (
                "link_basis_z1_values",
                "link_basis_z2_values",
                "segment_lengths",
                "weighted_masses",
            ):
                value = seeded(physical_operand(parameters, name, value))
            setattr(m, name, value)
    return m


def evaluate(recorder, q, v, dq, dv, outputs, tangents, parameters):
    """Launch the directional dynamics kernels for a homogeneous spatial batch."""
    m = model_data(recorder, parameters)
    device = recorder.device
    qs, vs = seeded(q, dq), seeded(v, dv)
    batch, n = v.shape
    history = wp.empty(
        (batch, m.weighted_masses.shape[0], n + 3), dtype=Spatial, device=device
    )
    wp.launch(chain, (batch, n + 2), [m, qs, vs, history], device=device)
    args = [a for t in (outputs, tangents) for a in (t.inertia, t.bias, t.gravity)]
    wp.launch(project, (batch, n, n + 2), [m, history, *args], device=device)


@wp.func
def strain_pair(
    d: RodStrainData,
    mapping: wp.array2d[wp.int32],
    q: wp.array2d[J.scalar],
    s: int,
    z: wp.float64,
    length: J.scalar,
    column: int,
):
    """Return the strain increment and one Jacobian column at a material point.

    Both indices and the one-row configuration exclude any base coordinates.
    The rate and bias outputs of field are unused here.
    """
    x, b = Spatial(), Spatial()
    for t in range(d.kinds.shape[1]):
        if d.kinds[s, t] != 0:
            a, rate, bias, gradient = field(d, s, z, t, column, mapping, q, q, 0, 0)
            for r in range(6):
                weight = J.constant(d.weights[s, t, r])
                if r < 3 and d.angular_scaling != 0:
                    weight = weight / length
                x = accumulate(x, r, a * weight)
                b = accumulate(b, r, gradient * weight)
    return x, b


def seeded(x, dx=None):
    """Pack an FP64 array with a tangent, or reuse an existing jet array."""
    if x.dtype == J.scalar:
        return x
    out = wp.empty(x.size, dtype=J.scalar, device=x.device)
    if x.size:
        wp.launch(
            seed,
            x.size,
            [x.flatten(), None if dx is None else dx.flatten(), out],
            device=x.device,
        )
    return out.reshape(x.shape)
