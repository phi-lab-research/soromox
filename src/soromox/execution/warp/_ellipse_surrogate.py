"""Differentiable local spline evaluation of elliptical section solutions."""

import warp as wp

from soromox.execution.warp.common.fixed_coefficients import cubic_spline_function
from soromox.systems.components import _ellipse_surrogate as data

_LOG_ASPECT = wp.constant(wp.float64(data.LOG_ASPECT))
_LOG_ODDS = wp.constant(wp.float64(data.LOG_ODDS))
_raw = cubic_spline_function(data.COEFFICIENTS, data.KNOTS)


@wp.func
def values(outer: wp.vec2d, inner: wp.vec2d, nu: wp.float64):
    """Return shear factors and the area-normalized torsion constant.

    Args:
        outer: Outer ellipse semiaxes in consistent length units.
        inner: Nested cavity semiaxes in the same axis order and units.
        nu: Poisson ratio for the Cowper shear reduction.

    Returns:
        Two shear factors and normalized torsion, as a tuple in JAX or three-vector in Warp.
    """
    a = wp.clamp(inner[0] / outer[0], wp.float64(0.005), wp.float64(0.995))
    b = wp.clamp(inner[1] / outer[1], wp.float64(0.005), wp.float64(0.995))
    r = wp.clamp(wp.log(outer[0] / outer[1]), -_LOG_ASPECT, _LOG_ASPECT)
    z = wp.vec3d(
        r / _LOG_ASPECT,
        wp.log(a / (wp.float64(1.0) - a)) / _LOG_ODDS,
        wp.log(b / (wp.float64(1.0) - b)) / _LOG_ODDS,
    )
    logs = _raw(z)
    mean = (z[1] + z[2]) / wp.float64(2.0)
    f = wp.float64(1.0) / (wp.float64(1.0) + wp.exp(-_LOG_ODDS * mean))
    correction = _raw(wp.vec3d(wp.float64(0.0), mean, mean))
    term = (wp.float64(1.0) + f * f) * (wp.float64(1.0) + f * f)
    k0 = wp.float64(6.0) * term / (wp.float64(7.0) * term + wp.float64(20.0) * f * f)
    kh = wp.float64(9.0) * term / (wp.float64(10.0) * term + wp.float64(26.0) * f * f)
    ky0 = wp.exp(logs[0] - correction[0]) * k0
    kz0 = wp.exp(logs[1] - correction[1]) * k0
    kyh = wp.exp(logs[2] - correction[2]) * kh
    kzh = wp.exp(logs[3] - correction[3]) * kh
    ky = (wp.float64(1.0) + nu) / (
        wp.float64(1.0) / ky0
        + wp.float64(2.0) * nu * (wp.float64(1.5) / kyh - wp.float64(1.0) / ky0)
    )
    kz = (wp.float64(1.0) + nu) / (
        wp.float64(1.0) / kz0
        + wp.float64(2.0) * nu * (wp.float64(1.5) / kzh - wp.float64(1.0) / kz0)
    )
    log_hom = _raw(wp.vec3d(z[0], mean, mean))[4]
    j0 = (
        wp.float64(3.141592653589793)
        / (wp.exp(r) + wp.exp(-r))
        * (wp.float64(1.0) - f * f * f * f)
    )
    return wp.vec3d(ky, kz, j0 * wp.exp(logs[4] - log_hom))


@wp.func
def _ramp(x: wp.float64):
    """Return a cubic transition on the unit interval.

    Args:
        x: Unclamped transition coordinate.

    Returns:
        Cubic transition clamped to [0, 1].
    """
    t = wp.clamp(x, wp.float64(0.0), wp.float64(1.0))
    return t * t * (wp.float64(3.0) - wp.float64(2.0) * t)


@wp.func
def weight(outer: wp.vec2d, inner: wp.vec2d):
    """Confine the polynomial representation to its training box.

    Args:
        outer: Outer ellipse semiaxes in consistent length units.
        inner: Nested cavity semiaxes in the same axis order and units.

    Returns:
        Smooth weight in [0, 1], with flat endpoint derivatives.
    """
    a, b = inner[0] / outer[0], inner[1] / outer[1]
    aspect = wp.max(outer[0] / outer[1], outer[1] / outer[0])
    return (
        _ramp((wp.float64(5.2) - aspect) / wp.float64(0.2))
        * _ramp((a - wp.float64(0.005)) / wp.float64(0.005))
        * _ramp((wp.float64(0.995) - a) / wp.float64(0.005))
        * _ramp((b - wp.float64(0.005)) / wp.float64(0.005))
        * _ramp((wp.float64(0.995) - b) / wp.float64(0.005))
    )
