"""Differentiable FP64 sectional mechanics for Warp-native rod models.

Specialize on validated geometry and constitutive choices once, then evaluate
runtime dimensions and Poisson ratios in caller-owned buffers. These kernels
belong to parameter preparation, before the kinematics/dynamics time loop.
They use the same unit-material convention as RodConstitutiveLaw.material_diagonals.
"""

from functools import cache

import warp as wp

from soromox.systems.components.cross_sections import (
    ELLIPSE_COSINES,
    ELLIPSE_MODE_PAIRS,
    ELLIPSE_QUADRATURE,
    ELLIPSE_SINES,
    ELLIPSE_WEIGHTS,
    CrossSectionGeometry,
)
from soromox.systems.components.rod_constitutive_laws import (
    RodConstitutiveLaw,
    TorsionRodModel,
    TransverseShearRodModel,
)

__all__ = [
    "rod_section_values",
    "rod_section_function",
    "rod_section_kernel",
    "project_rod_material_kernel",
]

# Define this locally: the dynamics spatial helpers disable Warp autodiff.
Vec6d = wp.types.vector(length=6, dtype=wp.float64)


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
def _complex_multiply(a: wp.vec2d, b: wp.vec2d):
    """Multiply two complex values represented as real/imaginary pairs.

    Args:
        a: First complex value as (real, imaginary).
        b: Second complex value as (real, imaginary).

    Returns:
        The complex product as a two-component FP64 vector.
    """
    return wp.vec2d(a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])


@wp.func
def _complex_divide(a: wp.vec2d, b: wp.vec2d):
    """Divide two complex values represented as real/imaginary pairs.

    Args:
        a: Complex numerator as (real, imaginary).
        b: Nonzero complex denominator as (real, imaginary).

    Returns:
        The complex quotient as a two-component FP64 vector.
    """
    return wp.vec2d(a[0] * b[0] + a[1] * b[1], a[1] * b[0] - a[0] * b[1]) / wp.dot(b, b)


@wp.func
def _complex_power(z: wp.vec2d, n: int):
    """Raise a complex value to a nonnegative integer power.

    Args:
        z: Complex base as (real, imaginary).
        n: Nonnegative integer exponent.

    Returns:
        The complex power as a two-component FP64 vector.
    """
    value = wp.vec2d(wp.float64(1.0), wp.float64(0.0))
    for _k in range(n):
        value = _complex_multiply(value, z)
    return value


@wp.func_grad(_complex_power)
def _complex_power_grad(z: wp.vec2d, n: int, adj_value: wp.vec2d):
    """Accumulate the reverse derivative of an integer complex power.

    Args:
        z: Complex base used in the forward evaluation.
        n: Nonnegative integer exponent, treated as static.
        adj_value: Incoming real/imaginary adjoint of the complex result.

    Returns:
        None. Accumulates the input derivative into wp.adjoint[z].
    """
    if n > 0:
        d = wp.float64(n) * _complex_power(z, n - 1)
        wp.adjoint[z] += wp.vec2d(
            wp.dot(adj_value, d), -adj_value[0] * d[1] + adj_value[1] * d[0]
        )


@wp.func
def _faber_data(z: wp.vec2d, ratio: wp.float64, n: int):
    """Evaluate a Faber polynomial and its analytic derivatives.

    Args:
        z: Scaled complex transverse coordinate as (real, imaginary).
        ratio: Outer ellipse shape ratio (a-b)/(a+b).
        n: Polynomial degree, at least one.

    Returns:
        Five complex pairs: polynomial value, first and second z derivatives, ratio
        derivative, and mixed z/ratio derivative.
    """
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
        pn = _complex_multiply(z, p) - ratio * p0
        dn = p + _complex_multiply(z, d) - ratio * d0
        ddn = wp.float64(2.0) * d + _complex_multiply(z, dd) - ratio * dd0
        rn = _complex_multiply(z, r) - ratio * r0 - p0
        drn = r + _complex_multiply(z, dr) - ratio * dr0 - d0
        p0, p = p, pn
        d0, d = d, dn
        dd0, dd = dd, ddn
        r0, r = r, rn
        dr0, dr = dr, drn
    return p, d, dd, r, dr


@wp.func
def _faber(z: wp.vec2d, ratio: wp.float64, scale: wp.float64, n: int):
    """Evaluate a Faber mode and its physical-coordinate derivative.

    Args:
        z: Scaled complex transverse coordinate as (real, imaginary).
        ratio: Outer ellipse shape ratio (a-b)/(a+b).
        scale: Derivative conversion factor 2/(a+b) for the normalized section.
        n: Polynomial degree, at least one.

    Returns:
        FP64 vector (Re(P), Im(P), Re(scale*dP/dz), Im(scale*dP/dz)).
    """
    p, d, dd, r, dr = _faber_data(z, ratio, n)
    return wp.vec4d(p[0], p[1], scale * d[0], scale * d[1])


@wp.func_grad(_faber)
def _faber_grad(
    z: wp.vec2d, ratio: wp.float64, scale: wp.float64, n: int, adj_value: wp.vec4d
):
    """Accumulate analytic adjoints of a Faber mode and its derivative.

    Args:
        z: Scaled complex coordinate used in the forward evaluation.
        ratio: Outer ellipse shape ratio (a-b)/(a+b).
        scale: Coordinate-derivative conversion factor.
        n: Polynomial degree, treated as static.
        adj_value: Incoming four-component adjoint of the polynomial and scaled
            derivative.

    Returns:
        None. Accumulates derivatives into wp.adjoint for z, ratio, and scale.
    """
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
def _ellipse_solve(g: _Matrix, rhs: _Vector):
    """Solve the equilibrated symmetric positive-definite section system.

    Args:
        g: Symmetric positive-definite matrix of size 2 * ELLIPSE_MODE_PAIRS.
        rhs: Right-hand-side vector of the same size.

    Returns:
        Solution of g*x = rhs in the original scaling. The custom adjoint differentiates
        the linear system.
    """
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


@wp.func_grad(_ellipse_solve)
def _ellipse_solve_grad(g: _Matrix, rhs: _Vector, adj_result: _Vector):
    """Accumulate adjoints by differentiating the section linear system.

    Args:
        g: Symmetric positive-definite matrix from the forward solve.
        rhs: Right-hand-side vector from the forward solve.
        adj_result: Incoming adjoint of the solution vector.

    Returns:
        None. Accumulates derivatives into wp.adjoint[g] and wp.adjoint[rhs].
    """
    x = _ellipse_solve(g, rhs)
    y = _ellipse_solve(g, adj_result)
    wp.adjoint[rhs] += y
    wp.adjoint[g] -= wp.outer(y, x)


@wp.func
def _ellipse_boundary_modes(
    outer: wp.vec2d,
    inner: wp.vec2d,
    boundary: wp.vec2d,
    orientation: wp.float64,
    point: int,
    torsion: bool,
    inner_boundary: bool,
):
    """Evaluate a complete harmonic mode vector at one boundary node.

    Args:
        outer: Normalized outer semiaxes in transverse-axis order.
        inner: Positive, strictly nested normalized cavity semiaxes.
        boundary: Semiaxes of the boundary being integrated.
        orientation: Material-outward normal sign: +1 outside or -1 at the cavity.
        point: Quadrature-node index in the first quadrant.
        torsion: Whether to use imaginary even torsion modes instead of real odd flexure
            modes.
        inner_boundary: Whether the node lies on the cavity contour, where the conformal
            map is known directly.

    Returns:
        Tuple (x, y, nx, ny, h, dn). The first four entries are normalized transverse
        coordinates and normal components multiplied by ds/dtheta. The vectors h and dn
        contain mode values and normal derivatives multiplied by ds/dtheta.
    """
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
        w = wp.vec2d(wp.float64(1.0), wp.float64(0.0)) - _complex_divide(
            wp.vec2d(focus2, wp.float64(0.0)), _complex_multiply(z, z)
        )
        sr = wp.sqrt((wp.length(w) + w[0]) / wp.float64(2.0))
        root = _complex_multiply(z, wp.vec2d(sr, w[1] / (wp.float64(2.0) * sr)))
        q = _complex_divide(wp.vec2d(inner[0] + inner[1], wp.float64(0.0)), z + root)
    h = _Vector(wp.float64(0.0))
    dn = _Vector(wp.float64(0.0))
    for k in range(_PAIRS):
        n = 2 * k + 1
        if torsion:
            n = 2 * k + 2
        poly = _faber(scale * z, ratio, scale, n)
        inv = _complex_power(q, n)
        deriv = -wp.float64(n) * _complex_divide(inv, root)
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
def _ellipse_boundary_integrals(outer: wp.vec2d, inner: wp.vec2d, torsion: bool):
    """Integrate the normalized elliptical section system over both boundaries.

    Args:
        outer: Normalized outer semiaxes in transverse-axis order.
        inner: Positive, strictly nested normalized cavity semiaxes.
        torsion: Select torsional warping when true or flexural warping when false.

    Returns:
        Tuple (g, rhs0, rhsnu, moment): the symmetric mode matrix, constant and
            Poisson-dependent load vectors, and shear-moment vector. For torsion, only g
            and rhs0 are used. Quadrature weights account for all four quadrants.
    """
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
            x, y, nx, ny, h, dn = _ellipse_boundary_modes(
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
    """Compute the solid-ellipse Cowper factor in one transverse direction.

    Args:
        a: Outer semiaxis along the applied shear direction, in metres.
        b: Outer semiaxis perpendicular to the applied shear direction, in metres.
        nu: Elastic Poisson ratio.

    Returns:
        Dimensionless effective shear factor for the direction along a.
    """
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
    """Compute one Cowper effective shear area for a hollow ellipse.

    Args:
        outer: Outer semiaxes in metres, with the applied shear direction first.
        inner: Positive, strictly nested cavity semiaxes in the same order, in metres.
        nu: Elastic Poisson ratio.

    Returns:
        Effective shear area in square metres for the first transverse axis.
    """
    length = wp.sqrt(outer[0] * outer[1])
    o, i = outer / length, inner / length
    g, r0, rnu, m = _ellipse_boundary_integrals(o, i, False)
    c = _ellipse_solve(g, r0 + nu * rnu)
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
    """Compute Saint-Venant torsion for a hollow ellipse.

    Args:
        outer: Outer semiaxes along material y/z, in metres.
        inner: Positive, strictly nested cavity semiaxes in the same order, in metres.

    Returns:
        Scalar torsion constant in metres to the fourth power.
    """
    length = wp.sqrt(outer[0] * outer[1])
    o, i = outer / length, inner / length
    g, r0, rnu, m = _ellipse_boundary_integrals(o, i, True)
    c = _ellipse_solve(g, r0)
    polar = (
        _PI
        / wp.float64(4.0)
        * (o[0] * o[1] * wp.dot(o, o) - i[0] * i[1] * wp.dot(i, i))
    )
    return length * length * length * length * (polar - wp.dot(r0, c))


@wp.func
def _section_properties(geometry: int, outer: wp.vec2d, inner: wp.vec2d) -> wp.vec4d:
    """Return the area and second moments of a centred section.

    Args:
        geometry: CrossSectionGeometry value: 0 for circular, 1 for rectangular,
            or 2 for elliptical sections. The caller validates this value.
        outer: Outer dimensions [m]: radius in the first slot for circles,
            height/width for rectangles, or elliptical semi-axes along y/z.
        inner: Centred cavity dimensions [m], in the same order as ``outer``.
            Use zero dimensions for solids.

    Returns:
        Vector ``(Ix, Iy, Iz, area)``. The first three entries are second moments
        [m^4], with ``Ix = Iy + Iz``; the last entry is material area [m^2].
    """
    a, b = outer[0], outer[1]
    c, d = inner[0], inner[1]
    area = wp.float64(0.0)
    iy = wp.float64(0.0)
    iz = wp.float64(0.0)
    pi = wp.float64(3.141592653589793)
    if geometry == 0:
        area = pi * (a * a - c * c)
        iy = pi * ((a * a * a * a) - (c * c * c * c)) / wp.float64(4.0)
        iz = iy
    elif geometry == 1:
        area = a * b - c * d
        iy = (a * (b * b * b) - c * (d * d * d)) / wp.float64(12.0)
        iz = (b * (a * a * a) - d * (c * c * c)) / wp.float64(12.0)
    else:
        area = pi * (a * b - c * d)
        iy = pi * (a * (b * b * b) - c * (d * d * d)) / wp.float64(4.0)
        iz = pi * ((a * a * a) * b - (c * c * c) * d) / wp.float64(4.0)
    return wp.vec4d(iy + iz, iy, iz, area)


@wp.func
def _rectangular_shear_area(
    depth: wp.float64,
    breadth: wp.float64,
    inner_depth: wp.float64,
    inner_breadth: wp.float64,
) -> wp.float64:
    """Compute a rectangular effective shear area from Jourawski stress energy.

    Three-point Gauss quadrature integrates Q²/b exactly within each strip of
    constant material breadth, including both symmetric halves of the section.

    Args:
        depth: Outer dimension along the applied shear direction [m].
        breadth: Outer dimension perpendicular to that direction [m].
        inner_depth: Centred cavity dimension along the shear direction [m].
            Use zero for a solid section.
        inner_breadth: Centred cavity dimension perpendicular to the shear [m].
            Use zero for a solid section. The caller validates that both cavity
            dimensions are smaller than their outer dimensions.

    Returns:
        Effective shear area [m^2] obtained by matching the energy of the
        assumed Jourawski shear field.
    """
    half = depth / wp.float64(2.0)
    inner_half = inner_depth / wp.float64(2.0)
    strip = half - inner_half
    central_breadth = breadth - inner_breadth
    energy = wp.float64(0.0)
    for i in range(3):
        node = wp.float64(0.0)
        weight = wp.float64(8.0) / wp.float64(9.0)
        if i != 1:
            node = wp.float64(i - 1) * wp.sqrt(wp.float64(3.0) / wp.float64(5.0))
            weight = wp.float64(5.0) / wp.float64(9.0)
        central_u = inner_half * (wp.float64(1.0) + node) / wp.float64(2.0)
        central_q = (
            central_breadth * (inner_half - central_u) * (inner_half + central_u)
            + breadth * strip * (half + inner_half)
        ) / wp.float64(2.0)
        outer_u = inner_half + strip * (wp.float64(1.0) + node) / wp.float64(2.0)
        outer_q = breadth * (half - outer_u) * (half + outer_u) / wp.float64(2.0)
        energy += weight * (
            inner_half * central_q * central_q / central_breadth
            + strip * outer_q * outer_q / breadth
        )
    moment = (
        breadth * (depth * depth * depth)
        - inner_breadth * (inner_depth * inner_depth * inner_depth)
    ) / wp.float64(12.0)
    return moment * moment / energy


@wp.func
def rod_section_values(
    geometry_id: int,
    effective: bool,
    saint_venant: bool,
    hollow: bool,
    outer: wp.vec2d,
    inner: wp.vec2d,
    nu: wp.float64,
):
    """Evaluate section properties for runtime or compile-time topology choices.

    Args:
        geometry_id: Validated circular (0), rectangular (1), or elliptical (2) family.
        effective: Whether to use effective rather than geometric shear areas.
        saint_venant: Whether to use the Saint-Venant torsion model.
        hollow: Whether inner dimensions define a centered cavity.
        outer: Radius, height/width, or ellipse semi-axes [m].
        inner: Cavity dimensions in the same layout [m]; ignored for solid sections.
        nu: Poisson ratio, used by circular and elliptical effective shear; must be in
            (-1, 0.5].

    Returns:
        result (tuple[Vec6d, Vec6d, Vec6d, Vec6d]): Inertia, unit Young's modulus,
            unit shear modulus and unit viscosity diagonals in angular-linear order.
            Rotational entries have units [m^4], translational entries [m^2].
    """
    cavity = wp.vec2d(wp.float64(0.0))
    if hollow:
        cavity = inner
    props = _section_properties(geometry_id, outer, cavity)
    polar, iy, iz, area = props[0], props[1], props[2], props[3]
    torsion = polar
    if saint_venant and geometry_id == 1:
        thickness = wp.min(outer[0], outer[1]) / wp.float64(2.0)
        if hollow:
            thickness = (outer[0] - cavity[0]) / wp.float64(2.0)
        mid_h, mid_w = outer[0] - thickness, outer[1] - thickness
        perimeter = wp.float64(2.0) * (mid_h + mid_w)
        mid_area = mid_h * mid_w
        torsion = wp.float64(4.0) * thickness * (
            mid_area * mid_area
        ) / perimeter + perimeter * (thickness * thickness * thickness) / wp.float64(
            3.0
        )
    elif saint_venant and geometry_id == 2:
        torsion = wp.float64(4.0) * iy * iz / (iy + iz)
        if hollow:
            torsion = hollow_ellipse_torsion(outer, cavity)
    sy, sz = area, area
    if effective and geometry_id == 0:
        ratio2 = (cavity[0] / outer[0]) * (cavity[0] / outer[0])
        ratio_term = (wp.float64(1.0) + ratio2) * (wp.float64(1.0) + ratio2)
        factor = (
            wp.float64(6.0)
            * (wp.float64(1.0) + nu)
            * ratio_term
            / (
                (wp.float64(7.0) + wp.float64(6.0) * nu) * ratio_term
                + (wp.float64(20.0) + wp.float64(12.0) * nu) * ratio2
            )
        )
        sy, sz = area * factor, area * factor
    elif effective and geometry_id == 1:
        sy = _rectangular_shear_area(outer[0], outer[1], cavity[0], cavity[1])
        sz = _rectangular_shear_area(outer[1], outer[0], cavity[1], cavity[0])
    elif effective and geometry_id == 2:
        sy = area * solid_ellipse_shear_factor(outer[0], outer[1], nu)
        sz = area * solid_ellipse_shear_factor(outer[1], outer[0], nu)
        if hollow:
            sy = hollow_ellipse_shear_area(outer, cavity, nu)
            sz = hollow_ellipse_shear_area(
                wp.vec2d(outer[1], outer[0]), wp.vec2d(cavity[1], cavity[0]), nu
            )
    zero = wp.float64(0.0)
    inertia = Vec6d(polar, iy, iz, area, area, area)
    young = Vec6d(zero, iy, iz, area, zero, zero)
    shear = Vec6d(torsion, zero, zero, zero, sy, sz)
    damping = Vec6d(
        torsion,
        wp.float64(3.0) * iy,
        wp.float64(3.0) * iz,
        wp.float64(3.0) * area,
        sy,
        sz,
    )
    return inertia, young, shear, damping


@cache
def rod_section_function(
    geometry: CrossSectionGeometry,
    law: RodConstitutiveLaw = RodConstitutiveLaw(),
    *,
    hollow: bool = False,
) -> wp.Function:
    """Build a differentiable Warp function for one rod section.

    The cache key contains geometry, law and cavity choices. Dimensions and
    elastic Poisson ratio remain runtime inputs. The caller validates finite
    positive dimensions, strictly interior cavities, a uniform rectangular
    wall, and ``-1 < nu <= 0.5`` for Cowper shear before launching.

    Args:
        geometry: Circular, rectangular or elliptical section family.
        law: Independent transverse-shear and torsion choices.
        hollow: Whether inner dimensions describe a centred cavity.

    Returns:
        Specialized function ``section(outer, inner, nu)`` returning
        ``(inertia, young, shear, damping)`` in angular-linear strain order.
        Multiply inertia by density, form stiffness as ``E * young + G * shear``,
        and form Kelvin–Voigt damping as ``eta * damping``. The returned
        function's docstring describes its arguments, component units and outputs.

    Raises:
        ValueError: If the geometry value or geometry/law/cavity combination
            is unsupported.
    """
    geometry = CrossSectionGeometry(geometry)
    law.validate_geometry(geometry, hollow)
    geometry_id = int(geometry)
    effective = law.transverse_shear == TransverseShearRodModel.EFFECTIVE_AREA
    saint_venant = law.torsion == TorsionRodModel.SAINT_VENANT

    @wp.func
    def section(outer: wp.vec2d, inner: wp.vec2d, nu: wp.float64):
        """Evaluate sectional inertia and unit-material constitutive diagonals.

        Geometry, law and cavity topology are fixed by the enclosing factory.

        Args:
            outer: Outer dimensions [m]: circle radius in slot zero (slot one is
                unused), rectangle height/width, or ellipse semi-axes along y/z.
            inner: Centred cavity dimensions [m], ordered like ``outer``. Solid
                specializations use zero cavity dimensions independently of this input.
            nu: Elastic Poisson ratio, dimensionless. Cowper shear requires
                ``-1 < nu <= 0.5`` and uses the same value for stiffness and damping.
                Other shear laws are independent of this input.

        Returns:
            Tuple ``(inertia, young, shear, damping)`` of six-vectors in angular-linear
            x/y/z order. ``inertia`` is ``(Ix, Iy, Iz, A, A, A)``, with moments [m^4]
            and area [m^2]. ``young`` is ``(0, Iy, Iz, A, 0, 0)``; ``shear`` is
            ``(J, 0, 0, 0, As_y, As_z)``; ``damping`` is
            ``(J, 3*Iy, 3*Iz, 3*A, As_y, As_z)``. J has units [m^4] and the
            effective shear areas have units [m^2]. Rotational mass inertia uses
            the polar moment Ix independently of the torsion constant J.
        """
        return rod_section_values(
            wp.static(geometry_id),
            wp.static(effective),
            wp.static(saint_venant),
            wp.static(hollow),
            outer,
            inner,
            nu,
        )

    return section


@cache
def rod_section_kernel(
    geometry: CrossSectionGeometry,
    law: RodConstitutiveLaw = RodConstitutiveLaw(),
    *,
    hollow: bool = False,
) -> wp.Kernel:
    """Build a batched kernel for the selected rod section law.

    Samples may span links or worlds sharing the static choices, including
    samples of tapered profiles. Allocate and retain input/output buffers before
    launching or capturing a CUDA graph. Launch the returned kernel with ``dim=N``.

    Args:
        geometry: Circular, rectangular or elliptical section family.
        law: Independent transverse-shear and torsion choices.
        hollow: Whether sections have a centred cavity.

    Returns:
        Specialized kernel ``evaluate(outer, inner, nu, inertia, young, shear,
        damping)`` that writes four arrays of shape ``(N, 6)``. Its docstring
        specifies every input and output buffer, component units and mutation.

    Raises:
        ValueError: If the geometry value or geometry/law/cavity combination
            is unsupported.
    """
    section = rod_section_function(geometry, law, hollow=hollow)

    @wp.kernel
    def evaluate(
        outer: wp.array[wp.vec2d],
        inner: wp.array[wp.vec2d],
        nu: wp.array[wp.float64],
        inertia: wp.array2d[wp.float64],
        young: wp.array2d[wp.float64],
        shear: wp.array2d[wp.float64],
        damping: wp.array2d[wp.float64],
    ):
        """Write the sectional inertia and material diagonals for a batch of samples.

        Launch with ``dim=N``. Geometry and law choices come from the enclosing
        factory. Each thread owns one row in each distinct caller-owned output.

        Args:
            outer: Outer dimensions [m], shape ``(N,)`` of two-component vectors.
                Store circle radius in slot zero, rectangle height/width, or ellipse
                semi-axes along material y/z.
            inner: Cavity dimensions [m], shape ``(N,)`` in the same vector layout.
                Solid specializations are independent of these values.
            nu: Elastic Poisson ratios, dimensionless, shape ``(N,)``. Used by
                Cowper shear in both stiffness and damping.
            inertia: Output unit-density inertia diagonals, shape ``(N, 6)``:
                ``(Ix, Iy, Iz, A, A, A)``, with angular entries [m^4] and linear
                entries [m^2].
            young: Output unit-Young's-modulus diagonals, shape ``(N, 6)``:
                ``(0, Iy, Iz, A, 0, 0)``. Moments are [m^4] and area is [m^2].
            shear: Output unit-shear-modulus diagonals, shape ``(N, 6)``:
                ``(J, 0, 0, 0, As_y, As_z)``. J is [m^4]; effective areas are [m^2].
            damping: Output unit-damping diagonals, shape ``(N, 6)``:
                ``(J, 3*Iy, 3*Iz, 3*A, As_y, As_z)``. Angular entries are [m^4]
                and linear entries are [m^2].

        Returns:
            None. Overwrites ``inertia``, ``young``, ``shear`` and ``damping`` in place.
        """
        sample = wp.tid()
        m, e, g, d = section(outer[sample], inner[sample], nu[sample])
        for row in range(6):
            inertia[sample, row] = m[row]
            young[sample, row] = e[row]
            shear[sample, row] = g[row]
            damping[sample, row] = d[row]

    return evaluate


@wp.kernel
def project_rod_material_kernel(
    offsets: wp.array[wp.int32],
    basis: wp.array3d[wp.float64],
    weights: wp.array[wp.float64],
    young: wp.array2d[wp.float64],
    shear: wp.array2d[wp.float64],
    damping: wp.array2d[wp.float64],
    young_operators: wp.array3d[wp.float64],
    shear_operators: wp.array3d[wp.float64],
    damping_operators: wp.array3d[wp.float64],
):
    """Project sectional material diagonals through GVS strain bases.

    Launch over ``(num_links, max_dof, max_dof)``. Each thread integrates one
    matrix entry of ``B.T @ diag(c) @ B`` over a link's contiguous sample range.
    Links may use different quadrature counts and sectional laws. The kernel
    supports reverse-mode differentiation through its floating-point inputs.

    Args:
        offsets: Sample boundaries, shape ``(num_links + 1,)``. Link i uses
            samples ``offsets[i]:offsets[i + 1]``.
        basis: Strain bases, shape ``(num_samples, 6, max_dof)``, including
            the model's rotational length scaling and zero-padded coordinates.
            Each row maps generalized coordinates to angular strain [1/m] or
            dimensionless linear strain in angular-linear x/y/z order.
        weights: Physical quadrature weights [m], shape ``(num_samples,)``,
            including each link's length.
        young: Unit-Young's-modulus diagonals, shape ``(num_samples, 6)``:
            ``(0, Iy, Iz, A, 0, 0)``, with moments [m^4] and area [m^2].
        shear: Unit-shear-modulus diagonals, shape ``(num_samples, 6)``:
            ``(J, 0, 0, 0, As_y, As_z)``, with J [m^4] and shear areas [m^2].
        damping: Unit-damping diagonals, shape ``(num_samples, 6)``:
            ``(J, 3*Iy, 3*Iz, 3*A, As_y, As_z)``, with angular entries [m^4]
            and linear entries [m^2].
        young_operators: Output unit-Young's-modulus matrices, shape
            ``(num_links, max_dof, max_dof)``.
        shear_operators: Output unit-shear-modulus matrices, same shape.
            Form generalized stiffness as ``E * young_operators + G * shear_operators``.
        damping_operators: Output unit-damping matrices, same shape.
            Form generalized damping as ``eta * damping_operators``.

    Returns:
        None. Overwrites all three output operator arrays in place. Their units
        follow the supplied generalized-coordinate basis and sectional diagonals.
    """
    link, row, column = wp.tid()
    e, g, d = wp.float64(0.0), wp.float64(0.0), wp.float64(0.0)
    for sample in range(offsets[link], offsets[link + 1]):
        for strain in range(6):
            factor = (
                weights[sample]
                * basis[sample, strain, row]
                * basis[sample, strain, column]
            )
            e += factor * young[sample, strain]
            g += factor * shear[sample, strain]
            d += factor * damping[sample, strain]
    young_operators[link, row, column] = e
    shear_operators[link, row, column] = g
    damping_operators[link, row, column] = d
