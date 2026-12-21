"""Directional physical operands for a spatial GVS model.

Section laws include custom adjoints (notably the hollow ellipse solve).
Use their scalar gradients locally, contracting with the seven material
directions at each quadrature point. All subsequent operations use jets.
"""

import warp as wp

from ..cross_sections import rod_section_values
from ..rod.jets import J, seeded
from ._parameter_kernels import _DesignData, _profile
from .parameters import PreparedGVSParameters

_Section = wp.types.vector(length=7, dtype=wp.float64)


@wp.func
def _section(x: _Section, geom: int, shear: int, torsion: int, hollow: int, entry: int):
    """Select one of the mass, elasticity and damping coefficients."""
    a, b, t = x[0], x[1], x[2]
    ai, bi = wp.float64(0.0), wp.float64(0.0)
    if hollow == 2:
        ai = t
        bi = x[3]
    elif hollow != 0:
        wall = wp.float64(2.0) * t if geom == 1 else t
        ai, bi = a - wall, b - wall
    nu = x[4] / (wp.float64(2.0) * x[5]) - wp.float64(1.0)
    md, yd, sd, dd = rod_section_values(
        geom,
        shear != 0,
        torsion != 0,
        hollow != 0,
        wp.vec2d(a, b),
        wp.vec2d(ai, bi),
        nu,
    )
    if entry < 6:
        return md[entry]
    if entry < 12:
        return x[4] * yd[entry - 6] + x[5] * sd[entry - 6]
    return x[6] * dd[entry - 12]


@wp.func
def _inputs(d: _DesignData, s: int, p: int):
    x = _Section()
    for i in range(4):
        x[i] = _profile(
            d.cross_section_coefficients,
            d.profile_starts,
            d.profile_counts,
            s,
            i,
            d.normalized_points[s, p],
        )
    x[4] = d.young_modulus[s]
    x[5] = d.shear_modulus[s]
    x[6] = d.material_damping[s]
    return x


@wp.kernel(enable_backward=False)
def _sections(
    d: _DesignData,
    delta: _DesignData,
    md: wp.array3d[J.scalar],
    kd: wp.array3d[J.scalar],
    dd: wp.array3d[J.scalar],
):
    s, p, i = wp.tid()
    x, dx = _inputs(d, s, p), _inputs(delta, s, p)
    val = _section(x, d.geometry[s], d.shear_law[s], d.torsion_law[s], d.hollow[s], i)
    grad, g1, g2, g3, g4, g5 = wp.grad(_section)(
        x, d.geometry[s], d.shear_law[s], d.torsion_law[s], d.hollow[s], i
    )
    jet = J.directional(val, wp.dot(grad, dx))
    if i < 6:
        md[s, p, i] = jet
    elif i < 12:
        kd[s, p, i - 6] = jet
    else:
        dd[s, p, i - 12] = jet


@wp.kernel(enable_backward=False)
def _geometry(
    d: _DesignData,
    length: wp.array[J.scalar],
    z1: wp.array2d[J.scalar],
    z2: wp.array2d[J.scalar],
    basis: wp.array4d[J.scalar],
    points: wp.array2d[J.scalar],
    weights: wp.array2d[J.scalar],
):
    """Convert normalized samples and angular bases to physical coordinates."""
    s = wp.tid()
    start = J.constant(wp.float64(0.0))
    for i in range(s):
        start += length[i]
    for p in range(points.shape[1]):
        points[s, p] = start + length[s] * d.normalized_points[s, p]
        weights[s, p] = length[s] * d.normalized_weights[s, p]
        for r in range(6):
            for local in range(basis.shape[3]):
                b = J.constant(d.raw_basis[s, p, r, local])
                if d.scale_rotations and r < 3:
                    b = b / length[s]
                basis[s, p, r, local] = b
    for c in range(d.cells):
        item = s * d.cells + c
        for local in range(z1.shape[1]):
            a, b2 = J.constant(d.raw_z1[item, local]), J.constant(d.raw_z2[item, local])
            if d.scale_rotations and d.rows[s, local] >= 0 and d.rows[s, local] < 3:
                a = a / length[s]
                b2 = b2 / length[s]
            z1[item, local] = a
            z2[item, local] = b2


@wp.kernel(enable_backward=False)
def _mass(
    d: _DesignData,
    delta: _DesignData,
    md: wp.array3d[J.scalar],
    weights: wp.array2d[J.scalar],
    m: wp.array2d[J.scalar],
):
    item, index = wp.tid()
    stride = weights.shape[1] + int(d.full)
    s, p = item // stride, item % stride
    r, c = index, index
    if d.full:
        r = index // 6
        c = index % 6
    value = J.constant(wp.float64(0.0))
    if p == weights.shape[1]:
        value = J.directional(d.tip_inertia[s, r, c], delta.tip_inertia[s, r, c])
    else:
        if d.inertia_mask[s] != 0:
            value = J.directional(
                d.sectional_inertia[s, p, r, c], delta.sectional_inertia[s, p, r, c]
            )
        elif r == c:
            value = md[s, p, r] * J.directional(d.density[s], delta.density[s])
        value = value * weights[s, p]
    m[item, index] = value


@wp.kernel(enable_backward=False)
def _passive(
    d: _DesignData,
    basis: wp.array4d[J.scalar],
    weights: wp.array2d[J.scalar],
    kd: wp.array3d[J.scalar],
    dd: wp.array3d[J.scalar],
    stiffness: wp.array2d[J.scalar],
    damping: wp.array2d[J.scalar],
):
    i, j = wp.tid()
    k, c = J.constant(d.joint_stiffness[i, j]), J.constant(d.joint_damping[i, j])
    for s in range(weights.shape[0]):
        a, b = d.mapping[s, i], d.mapping[s, j]
        if a >= 0 and b >= 0:
            for p in range(weights.shape[1]):
                for r in range(6):
                    product = basis[s, p, r, a] * basis[s, p, r, b] * weights[s, p]
                    k += product * kd[s, p, r]
                    c += product * dd[s, p, r]
    stiffness[i, j] = k
    damping[i, j] = c


def prepare(owner, directions):
    """Pack validated physical leaves into one directional operand bundle."""
    from ..evaluator import _check_array, _require_forward_mode

    _require_forward_mode()
    owner.validate()
    names = owner.parameter_names if owner.full else owner.parameter_names[:6]
    if set(directions).difference(names):
        raise ValueError("Unknown or inactive physical parameter direction")
    for key, value in directions.items():
        _check_array(value, getattr(owner, key).shape, owner.device)
    d, delta = _DesignData(), _DesignData()
    for name in _DesignData.vars:
        if not hasattr(owner, name):
            continue
        x = getattr(owner, name)
        setattr(d, name, x)
        if name in owner.parameter_names:
            x = (
                directions[name]
                if name in directions
                else wp.zeros_like(x, requires_grad=False)
            )
        setattr(delta, name, x)

    def empty(shape):
        return wp.empty(shape, dtype=J.scalar, device=owner.device)

    def launch(kernel, shape, *args):
        wp.launch(kernel, shape, list(args), device=owner.device)

    md, kd, dd = (empty((*owner.normalized_points.shape, 6)) for _ in range(3))
    launch(_sections, (*owner.normalized_points.shape, 18), d, delta, md, kd, dd)
    length = seeded(d.length, delta.length)
    z1, z2, basis, points, weights = (
        empty(x.shape)
        for x in (
            d.raw_z1,
            d.raw_z2,
            d.raw_basis,
            d.normalized_points,
            d.normalized_weights,
        )
    )
    launch(_geometry, owner.segments, d, length, z1, z2, basis, points, weights)
    masses = empty(owner.workspace_shapes["masses"])
    launch(_mass, masses.shape, d, delta, md, weights, masses)
    k, c = empty(d.joint_stiffness.shape), empty(d.joint_damping.shape)
    launch(_passive, k.shape, d, basis, weights, kd, dd, k, c)
    return PreparedGVSParameters(
        length,
        z1,
        z2,
        masses,
        k,
        c,
        basis,
        points,
        weights,
        kd,
        dd,
        d.joint_stiffness,
        d.joint_damping,
    )
