# ruff: noqa: UP018
"""Stable scalar coefficients of planar and spatial left Jacobians."""

import warp as wp

from soromox.execution.warp.common.polynomials import horner
from soromox.utils.lie_algebra import _jacobian_series as series

_SHORT_SQ = wp.constant(wp.float64(series.SHORT_ANGLE**2))
_SERIES_SQ = wp.constant(wp.float64(series.SERIES_ANGLE**2))
_MIN_ANGLE = wp.constant(wp.float64(series.SERIES_ANGLE))
_MAX_ANGLE = wp.constant(wp.float64(series.MAX_SERIES_ANGLE))

# Keep the frequent small segment rotations on short, unrolled polynomials.
_short_sinc, _short_cosc, _short_tanc = (horner(row[:5]) for row in series.FORWARD)
_short_dcosc, _short_dtanc = (horner(row[:5]) for row in series.FORWARD_D1[1:])
_short_c1, _short_c2, _short_c3, _short_c4 = (horner(row[:5]) for row in series.SPATIAL)
_short_dc3, _short_dc4 = (horner(row[:5]) for row in series.SPATIAL_D1[2:])

# Ten terms suffice for the values and slopes at one radian.
_mid_cosc, _mid_tanc = (horner(row[:10]) for row in series.FORWARD[1:])
_mid_dcosc, _mid_dtanc = (horner(row[:10]) for row in series.FORWARD_D1[1:])
_cosc, _tanc = map(horner, series.FORWARD[1:])
_dcosc, _dtanc = map(horner, series.FORWARD_D1[1:])
_c1, _c2, _c3, _c4 = (horner(row[:13]) for row in series.SPATIAL)
_dc3, _dc4 = (horner(row[:11]) for row in series.SPATIAL_D1[2:])


@wp.func
def forward_series(x: wp.float64) -> wp.vec3d:
    """Evaluate sinc, cosc and tanc at a small squared angle."""
    return wp.vec3d(_short_sinc(x), _short_cosc(x), _short_tanc(x))


@wp.func
def _planar_cutoff(cutoff: wp.float64) -> wp.float64:
    """Keep the requested planar series inside its validity interval."""
    return wp.clamp(cutoff, _MIN_ANGLE, _MAX_ANGLE)


@wp.func
def planar_coefficients(z: wp.float64, cutoff: wp.float64) -> wp.vec3d:
    """Evaluate stable scalar coefficients for planar exponential operators.

    Args:
        z: Integrated planar rotation.
        cutoff: Magnitude below which a polynomial expansion is used.

    Returns:
        Stable ``(sinc, cosc, tanc)`` coefficients.
    """
    x = z * z
    if x <= _SHORT_SQ:
        return forward_series(x)
    if x <= wp.float64(1.0):
        tanc = _mid_tanc(x)
        return wp.vec3d(wp.float64(1.0) - x * tanc, _mid_cosc(x), tanc)
    if wp.abs(z) <= _planar_cutoff(cutoff):
        tanc = _tanc(x)
        return wp.vec3d(wp.float64(1.0) - x * tanc, _cosc(x), tanc)
    sine = wp.sin(z)
    cosine = wp.cos(z)
    return wp.vec3d(
        sine / z,
        (wp.float64(1.0) - cosine) / x,
        (z - sine) / (x * z),
    )


@wp.func
def planar_slopes(z: wp.float64, cutoff: wp.float64) -> wp.vec2d:
    """Differentiate planar exponential coefficients with respect to ``z**2``.

    Args:
        z: Integrated planar rotation.
        cutoff: Magnitude below which a polynomial expansion is used.

    Returns:
        Derivatives of ``(cosc, tanc)`` in ``z**2``. The remaining derivative
        follows from ``sinc_x = (tanc - cosc)/2``.
    """
    x = z * z
    if x <= _SHORT_SQ:
        return wp.vec2d(_short_dcosc(x), _short_dtanc(x))
    if x <= wp.float64(1.0):
        return wp.vec2d(_mid_dcosc(x), _mid_dtanc(x))
    if wp.abs(z) <= _planar_cutoff(cutoff):
        return wp.vec2d(_dcosc(x), _dtanc(x))
    sine = wp.sin(z)
    cosine = wp.cos(z)
    return wp.vec2d(
        (z * sine + wp.float64(2.0) * cosine - wp.float64(2.0))
        / (wp.float64(2.0) * x * x),
        (wp.float64(3.0) * sine - wp.float64(2.0) * z - z * cosine)
        / (wp.float64(2.0) * x * x * z),
    )


@wp.func
def spatial_left_jacobian_coefficients(angle_sq: wp.float64) -> wp.vec4d:
    """Evaluate stable coefficients for the SE(3) left tangent polynomial.

    Args:
        angle_sq: Squared norm of the rotational exponential coordinate.

    Returns:
        Four coefficients multiplying the first through fourth powers of the
        spatial adjoint operator.
    """
    if angle_sq <= _SHORT_SQ:
        return wp.vec4d(
            _short_c1(angle_sq),
            _short_c2(angle_sq),
            _short_c3(angle_sq),
            _short_c4(angle_sq),
        )
    if angle_sq <= _SERIES_SQ:
        return wp.vec4d(_c1(angle_sq), _c2(angle_sq), _c3(angle_sq), _c4(angle_sq))
    theta = wp.sqrt(angle_sq)
    sine = wp.sin(theta)
    cosine = wp.cos(theta)
    theta2 = theta * theta
    theta3 = theta2 * theta
    theta4 = theta2 * theta2
    theta5 = theta4 * theta
    c1 = (wp.float64(4.0) - wp.float64(4.0) * cosine - theta * sine) / (
        wp.float64(2.0) * theta2
    )
    c2 = (wp.float64(4.0) * theta - wp.float64(5.0) * sine + theta * cosine) / (
        wp.float64(2.0) * theta3
    )
    c3 = (wp.float64(2.0) - wp.float64(2.0) * cosine - theta * sine) / (
        wp.float64(2.0) * theta4
    )
    c4 = (wp.float64(2.0) * theta - wp.float64(3.0) * sine + theta * cosine) / (
        wp.float64(2.0) * theta5
    )
    return wp.vec4d(c1, c2, c3, c4)


@wp.func
def spatial_left_jacobian_derivatives(angle_sq: wp.float64) -> wp.vec4d:
    """Differentiate left-tangent coefficients with respect to angle squared.

    Args:
        angle_sq: Squared norm of the rotational exponential coordinate.

    Returns:
        Derivatives of the four left-tangent coefficients.
    """
    d3 = wp.float64(0.0)
    d4 = wp.float64(0.0)
    if angle_sq <= _SHORT_SQ:
        d3 = _short_dc3(angle_sq)
        d4 = _short_dc4(angle_sq)
    elif angle_sq <= _SERIES_SQ:
        d3 = _dc3(angle_sq)
        d4 = _dc4(angle_sq)
    else:
        theta = wp.sqrt(angle_sq)
        sine = wp.sin(theta)
        cosine = wp.cos(theta)
        theta2 = theta * theta
        theta3 = theta2 * theta
        theta6 = theta3 * theta3
        theta7 = theta6 * theta
        common = (
            -wp.float64(8.0)
            + (wp.float64(8.0) - theta2) * cosine
            + wp.float64(5.0) * theta * sine
        )
        alternate = (
            -wp.float64(8.0) * theta
            + (wp.float64(15.0) - theta2) * sine
            - wp.float64(7.0) * theta * cosine
        )
        d3 = common / (wp.float64(4.0) * theta6)
        d4 = alternate / (wp.float64(4.0) * theta7)
    return wp.vec4d(angle_sq * d3, angle_sq * d4, d3, d4)


_ddcosc, _ddtanc = map(horner, series.FORWARD_D2[1:])
_ddc3, _ddc4 = (horner(row[:11]) for row in series.SPATIAL_D2[2:])


@wp.func
def planar_second_derivatives(
    z: wp.float64, cutoff: wp.float64, values: wp.vec3d, slopes: wp.vec2d
) -> wp.vec2d:
    """Evaluate cosc'' and tanc'' in x = z² from their first derivatives."""
    x = z * z
    if wp.abs(z) <= _planar_cutoff(cutoff):
        return wp.vec2d(_ddcosc(x), _ddtanc(x))
    dsinc = wp.float64(0.5) * (values[2] - values[1])
    return wp.vec2d(
        dsinc - wp.float64(4.0) * slopes[0], slopes[0] - wp.float64(5.0) * slopes[1]
    ) / (wp.float64(2.0) * x)


@wp.func
def spatial_left_jacobian_second_derivatives(
    angle_sq: wp.float64, slopes: wp.vec4d
) -> wp.vec4d:
    """Evaluate d²c/dx² using dc/dx at the same squared rotation angle x.

    Only c3 and c4 require independent series. The remaining two follow
    from differentiating c1' = x c3' and c2' = x c4'.
    """
    d3 = slopes[2]
    d4 = slopes[3]
    e3 = wp.float64(0.0)
    e4 = wp.float64(0.0)
    if angle_sq <= _SERIES_SQ:
        e3 = _ddc3(angle_sq)
        e4 = _ddc4(angle_sq)
    else:
        # The theta derivative of the numerator of c4' is the numerator of c3'.
        theta = wp.sqrt(angle_sq)
        theta3 = theta * angle_sq
        numerator_rate = (angle_sq - wp.float64(3.0)) * wp.sin(theta) + wp.float64(
            3.0
        ) * theta * wp.cos(theta)
        e3 = (
            numerator_rate / (wp.float64(8.0) * theta3 * theta3 * theta)
            - wp.float64(3.0) * d3 / angle_sq
        )
        e4 = (d3 - wp.float64(7.0) * d4) / (wp.float64(2.0) * angle_sq)
    return wp.vec4d(d3 + angle_sq * e3, d4 + angle_sq * e4, e3, e4)
