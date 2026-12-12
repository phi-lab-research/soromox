"""Native differentiable harmonic section solves shared with the JAX model."""

import warp as wp

from soromox.systems.components._elliptical_sections import (
    ELLIPSE_COSINES,
    ELLIPSE_MODE_PAIRS,
    ELLIPSE_QUADRATURE,
    ELLIPSE_SINES,
    ELLIPSE_WEIGHTS,
)

_PAIRS = wp.constant(ELLIPSE_MODE_PAIRS)
_SIZE = wp.constant(2 * ELLIPSE_MODE_PAIRS)
_QUAD = wp.constant(ELLIPSE_QUADRATURE)
_Vector = wp.types.vector(length=2 * ELLIPSE_MODE_PAIRS, dtype=wp.float64)
_Matrix = wp.types.matrix(
    shape=(2 * ELLIPSE_MODE_PAIRS, 2 * ELLIPSE_MODE_PAIRS), dtype=wp.float64
)
_QuadratureVector = wp.types.vector(length=ELLIPSE_QUADRATURE, dtype=wp.float64)
_cosines = wp.constant(_QuadratureVector(*ELLIPSE_COSINES))
_sines = wp.constant(_QuadratureVector(*ELLIPSE_SINES))
_weights = wp.constant(_QuadratureVector(*ELLIPSE_WEIGHTS))
_PI = wp.constant(wp.float64(3.141592653589793))


@wp.func
def _mul(a: wp.vec2d, b: wp.vec2d):
    return wp.vec2d(a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])


@wp.func
def _div(a: wp.vec2d, b: wp.vec2d):
    return wp.vec2d(a[0] * b[0] + a[1] * b[1], a[1] * b[0] - a[0] * b[1]) / wp.dot(b, b)


@wp.func
def _power(z: wp.vec2d, n: int):
    value = wp.vec2d(wp.float64(1.0), wp.float64(0.0))
    for _k in range(n):
        value = _mul(value, z)
    return value


@wp.func_grad(_power)
def _power_grad(z: wp.vec2d, n: int, adj_value: wp.vec2d):
    if n > 0:
        d = wp.float64(n) * _power(z, n - 1)
        wp.adjoint[z] += wp.vec2d(
            wp.dot(adj_value, d), -adj_value[0] * d[1] + adj_value[1] * d[0]
        )


@wp.func
def _faber_data(z: wp.vec2d, ratio: wp.float64, n: int):
    """Return polynomial and analytic derivatives in z and shape ratio."""
    p0 = wp.vec2d(wp.float64(2.0), wp.float64(0.0))
    p = z
    d0 = wp.vec2d(wp.float64(0.0))
    d = wp.vec2d(wp.float64(1.0), wp.float64(0.0))
    dd0 = wp.vec2d(wp.float64(0.0))
    dd = wp.vec2d(wp.float64(0.0))
    r0 = wp.vec2d(wp.float64(0.0))
    r = wp.vec2d(wp.float64(0.0))
    dr0 = wp.vec2d(wp.float64(0.0))
    dr = wp.vec2d(wp.float64(0.0))
    for _k in range(2, n + 1):
        pn = _mul(z, p) - ratio * p0
        dn = p + _mul(z, d) - ratio * d0
        ddn = wp.float64(2.0) * d + _mul(z, dd) - ratio * dd0
        rn = _mul(z, r) - ratio * r0 - p0
        drn = r + _mul(z, dr) - ratio * dr0 - d0
        p0, p = p, pn
        d0, d = d, dn
        dd0, dd = dd, ddn
        r0, r = r, rn
        dr0, dr = dr, drn
    return p, d, dd, r, dr


@wp.func
def _faber(z: wp.vec2d, ratio: wp.float64, scale: wp.float64, n: int):
    p, d, dd, r, dr = _faber_data(z, ratio, n)
    return wp.vec4d(p[0], p[1], scale * d[0], scale * d[1])


@wp.func_grad(_faber)
def _faber_grad(
    z: wp.vec2d, ratio: wp.float64, scale: wp.float64, n: int, adj_value: wp.vec4d
):
    p, d, dd, r, dr = _faber_data(z, ratio, n)
    ap = wp.vec2d(adj_value[0], adj_value[1])
    ad = wp.vec2d(adj_value[2], adj_value[3])
    wp.adjoint[z] += wp.vec2d(
        wp.dot(ap, d) + scale * wp.dot(ad, dd),
        -ap[0] * d[1] + ap[1] * d[0] + scale * (-ad[0] * dd[1] + ad[1] * dd[0]),
    )
    wp.adjoint[ratio] += wp.dot(ap, r) + scale * wp.dot(ad, dr)
    wp.adjoint[scale] += wp.dot(ad, d)


@wp.func
def _solve(g: _Matrix, rhs: _Vector):
    """Equilibrated SPD solve; its adjoint differentiates the linear system."""
    scale = _Vector(wp.float64(0.0))
    lower = _Matrix(wp.float64(0.0))
    for i in range(_SIZE):
        scale[i] = wp.sqrt(g[i, i])
    for i in range(_SIZE):
        for j in range(i + 1):
            value = g[i, j] / (scale[i] * scale[j])
            for k in range(j):
                value -= lower[i, k] * lower[j, k]
            if i == j:
                lower[i, j] = wp.sqrt(value)
            else:
                lower[i, j] = value / lower[j, j]
    forward = _Vector(wp.float64(0.0))
    for i in range(_SIZE):
        value = rhs[i] / scale[i]
        for k in range(i):
            value -= lower[i, k] * forward[k]
        forward[i] = value / lower[i, i]
    result = _Vector(wp.float64(0.0))
    for reverse in range(_SIZE):
        i = _SIZE - 1 - reverse
        value = forward[i]
        for k in range(i + 1, _SIZE):
            value -= lower[k, i] * result[k]
        result[i] = value / lower[i, i]
    for i in range(_SIZE):
        result[i] = result[i] / scale[i]
    return result


@wp.func_grad(_solve)
def _solve_grad(g: _Matrix, rhs: _Vector, adj_result: _Vector):
    x = _solve(g, rhs)
    y = _solve(g, adj_result)
    wp.adjoint[rhs] += y
    wp.adjoint[g] -= wp.outer(y, x)


@wp.func
def _boundary_modes(
    outer: wp.vec2d,
    inner: wp.vec2d,
    boundary: wp.vec2d,
    orientation: wp.float64,
    point: int,
    torsion: bool,
    inner_boundary: bool,
):
    """Evaluate a complete mode vector before differentiating its products."""
    scale = wp.float64(2.0) / (outer[0] + outer[1])
    ratio = (outer[0] - outer[1]) / (outer[0] + outer[1])
    focus2 = inner[0] * inner[0] - inner[1] * inner[1]
    x, y = boundary[0] * _cosines[point], boundary[1] * _sines[point]
    nx, ny = (
        orientation * boundary[1] * _cosines[point],
        orientation * boundary[0] * _sines[point],
    )
    z = wp.vec2d(x, y)
    root = wp.vec2d(wp.float64(0.0))
    q = wp.vec2d(wp.float64(0.0))
    if inner_boundary:
        root = wp.vec2d(inner[1] * _cosines[point], inner[0] * _sines[point])
        q = wp.vec2d(_cosines[point], -_sines[point])
    else:
        w = wp.vec2d(wp.float64(1.0), wp.float64(0.0)) - _div(
            wp.vec2d(focus2, wp.float64(0.0)), _mul(z, z)
        )
        sr = wp.sqrt((wp.length(w) + w[0]) / wp.float64(2.0))
        root = _mul(z, wp.vec2d(sr, w[1] / (wp.float64(2.0) * sr)))
        q = _div(wp.vec2d(inner[0] + inner[1], wp.float64(0.0)), z + root)
    h = _Vector(wp.float64(0.0))
    dn = _Vector(wp.float64(0.0))
    for k in range(_PAIRS):
        n = 2 * k + 1
        if torsion:
            n = 2 * k + 2
        poly = _faber(scale * z, ratio, scale, n)
        inv = _power(q, n)
        deriv = -wp.float64(n) * _div(inv, root)
        if torsion:
            h[k] = poly[1]
            dn[k] = poly[3] * nx + poly[2] * ny
            h[k + _PAIRS] = inv[1]
            dn[k + _PAIRS] = deriv[1] * nx + deriv[0] * ny
        else:
            h[k] = poly[0]
            dn[k] = poly[2] * nx - poly[3] * ny
            h[k + _PAIRS] = inv[0]
            dn[k + _PAIRS] = deriv[0] * nx - deriv[1] * ny
    return x, y, nx, ny, h, dn


@wp.func
def _assemble(outer: wp.vec2d, inner: wp.vec2d, torsion: bool):
    """Integrate one quadrant of both boundaries before the nonlinear solve."""
    g = _Matrix(wp.float64(0.0))
    rhs0 = _Vector(wp.float64(0.0))
    rhsnu = _Vector(wp.float64(0.0))
    moment = _Vector(wp.float64(0.0))
    for side in range(2):
        boundary = outer
        orientation = wp.float64(1.0)
        if side == 1:
            boundary = inner
            orientation = wp.float64(-1.0)
        for point in range(_QUAD):
            x, y, nx, ny, h, dn = _boundary_modes(
                outer, inner, boundary, orientation, point, torsion, side == 1
            )
            weight = _weights[point]
            g += weight * wp.outer(h, dn)
            if torsion:
                rhs0 += weight * (y * nx - x * ny) * h
            else:
                rhs0 += weight * x * x * nx * h
                rhsnu += (
                    weight * ((x * x - y * y) * nx / wp.float64(2.0) + x * y * ny) * h
                )
                moment += weight * (
                    x * x * nx / wp.float64(2.0) * h - x * x * x / wp.float64(6.0) * dn
                )
    return (g + wp.transpose(g)) / wp.float64(2.0), rhs0, rhsnu, moment


@wp.func
def solid_ellipse_shear_factor(a: wp.float64, b: wp.float64, nu: wp.float64):
    scale = wp.max(a, b)
    aa, bb = a / scale, b / scale
    a2, b2 = aa * aa, bb * bb
    return (
        wp.float64(12.0)
        * (wp.float64(1.0) + nu)
        * a2
        * (wp.float64(3.0) * a2 + b2)
        / (
            (wp.float64(40.0) + wp.float64(37.0) * nu) * a2 * a2
            + (wp.float64(16.0) + wp.float64(10.0) * nu) * a2 * b2
            + nu * b2 * b2
        )
    )


@wp.func
def hollow_ellipse_shear_area(outer: wp.vec2d, inner: wp.vec2d, nu: wp.float64):
    length = wp.sqrt(outer[0] * outer[1])
    o, i = outer / length, inner / length
    g, r0, rnu, m = _assemble(o, i, False)
    c = _solve(g, r0 + nu * rnu)
    fw = wp.dot(m, c) - _PI / wp.float64(24.0) * (
        wp.pow(o[0], wp.float64(5.0)) * o[1] - wp.pow(i[0], wp.float64(5.0)) * i[1]
    )
    area = _PI * (o[0] * o[1] - i[0] * i[1])
    ix = _PI / wp.float64(4.0) * (o[0] * o[0] * o[0] * o[1] - i[0] * i[0] * i[0] * i[1])
    iy = _PI / wp.float64(4.0) * (o[1] * o[1] * o[1] * o[0] - i[1] * i[1] * i[1] * i[0])
    factor = (
        wp.float64(2.0)
        * (wp.float64(1.0) + nu)
        * ix
        * ix
        / (area * fw - nu / wp.float64(2.0) * ix * (ix - iy))
    )
    return length * length * area * factor


@wp.func
def hollow_ellipse_torsion(outer: wp.vec2d, inner: wp.vec2d):
    length = wp.sqrt(outer[0] * outer[1])
    o, i = outer / length, inner / length
    g, r0, rnu, m = _assemble(o, i, True)
    c = _solve(g, r0)
    polar = (
        _PI
        / wp.float64(4.0)
        * (o[0] * o[1] * wp.dot(o, o) - i[0] * i[1] * wp.dot(i, i))
    )
    return length * length * length * length * (polar - wp.dot(r0, c))
