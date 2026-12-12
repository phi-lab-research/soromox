"""Differentiable polynomial evaluation of elliptical section solutions."""

import warp as wp

from soromox.execution.warp.common.fixed_coefficients import chebyshev_function
from soromox.systems.components import _ellipse_surrogate as data

R1 = data.FIRST.shape[1]
R2 = data.LAST.shape[0]
Intermediate = wp.types.vector(length=R2, dtype=wp.float64)
MiddleVector = wp.types.vector(length=R1 * R2, dtype=wp.float64)
Vec5 = wp.types.vector(length=5, dtype=wp.float64)
First = wp.types.vector(length=data.FIRST.shape[1], dtype=wp.float64)
Middle = wp.types.matrix(
    shape=(data.FIRST.shape[1], data.LAST.shape[0]), dtype=wp.float64
)
Last = wp.types.matrix(shape=(data.LAST.shape[0], 5), dtype=wp.float64)
_LOG_ASPECT = wp.constant(wp.float64(data.LOG_ASPECT))
_LOG_ODDS = wp.constant(wp.float64(data.LOG_ODDS))


_first = chebyshev_function(data.FIRST)
_middle = chebyshev_function(data.MIDDLE.transpose(1, 0, 2).reshape(data.ORDER, -1))
_last = chebyshev_function(data.LAST.transpose(1, 0, 2).reshape(data.ORDER, -1))
_circle = chebyshev_function(data.CIRCLE)
_homothetic = chebyshev_function(data.HOMOTHETIC.T)


@wp.func
def _contract(a: First, b: MiddleVector):
    """Contract the first two factors before the final matrix product.

    Args:
        a: First factor or property vector.
        b: Second factor or property vector.

    Returns:
        Vector obtained by contracting the first and middle polynomial factors.
    """
    result = Intermediate(wp.float64(0.0))
    for i in range(R1):
        for j in range(R2):
            result[j] += a[i] * b[i * R2 + j]
    return result


@wp.func
def _raw(z: wp.vec3d):
    """Contract the three polynomial factors into five logarithmic properties.

    Args:
        z: Normalized polynomial coordinate, scalar or three-vector as applicable.

    Returns:
        Five logarithms: both shear factors at nu=0 and 0.5, and J/(a*b)^2.
    """
    intermediate = _contract(_first(z[0]), _middle(z[1]))
    c = _last(z[2])
    result = Vec5(wp.float64(0.0))
    for j in range(R2):
        for k in range(5):
            result[k] += intermediate[j] * c[j * 5 + k]
    return result


# The homothetic restriction has one coefficient per aspect polynomial degree.
AspectVector = wp.types.vector(length=data.ORDER, dtype=wp.float64)


@wp.func
def _aspect_series(z: wp.float64, c: AspectVector):
    """Evaluate a series whose coefficients depend on the mean cavity size.

    Args:
        z: Normalized polynomial coordinate, scalar or three-vector as applicable.
        c: Chebyshev coefficient vector.

    Returns:
        Scalar polynomial value at the given aspect coordinate.
    """
    previous, current = wp.float64(0.0), wp.float64(0.0)
    for reverse in range(data.ORDER - 1):
        k = data.ORDER - 1 - reverse
        following = wp.float64(2.0) * z * current - previous + c[k]
        previous, current = current, following
    return z * current - previous + c[0]


@wp.func_grad(_aspect_series)
def _aspect_series_grad(z: wp.float64, c: AspectVector, adj_result: wp.float64):
    """Accumulate the coordinate and coefficient derivatives of a series.

    Args:
        z: Normalized polynomial coordinate, scalar or three-vector as applicable.
        c: Chebyshev coefficient vector.
        adj_result: Incoming derivative of the returned scalar.

    Returns:
        None. Accumulates derivatives into the coordinate and coefficients.
    """
    previous, current = wp.float64(1.0), z + wp.float64(0.0)
    dp, dc = wp.float64(0.0), wp.float64(1.0)
    wp.adjoint[c][0] += adj_result
    wp.adjoint[c][1] += adj_result * z
    wp.adjoint[z] += adj_result * c[1]
    for k in range(2, data.ORDER):
        following = wp.float64(2.0) * z * current - previous
        df = wp.float64(2.0) * current + wp.float64(2.0) * z * dc - dp
        wp.adjoint[c][k] += adj_result * following
        wp.adjoint[z] += adj_result * c[k] * df
        previous, current = current, following
        dp, dc = dc, df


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
    left, right = _raw(z), _raw(wp.vec3d(-z[0], z[2], z[1]))
    logs = (left + Vec5(right[1], right[0], right[3], right[2], right[4])) / wp.float64(
        2.0
    )
    mean = (z[1] + z[2]) / wp.float64(2.0)
    f = wp.float64(1.0) / (wp.float64(1.0) + wp.exp(-_LOG_ODDS * mean))
    correction = _circle(mean)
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
    log_hom = _aspect_series(z[0], _homothetic(mean))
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
