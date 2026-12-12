"""Differentiable local spline evaluation of elliptical section solutions."""

import warp as wp

from soromox.execution.warp.common.fixed_coefficients import cubic_spline_function
from soromox.systems.components import _ellipse_surrogate as data

_LOG_ASPECT = wp.constant(wp.float64(data.LOG_ASPECT))
_LOG_ODDS = wp.constant(wp.float64(data.LOG_ODDS))
_raw = cubic_spline_function(data.COEFFICIENTS, data.KNOTS)


def _limit_function():
    """Evaluate the two spline restrictions without extra 3D lookups.

    Returns:
        Warp function for circular shear and homothetic torsion in log units.
    """
    size = data.COEFFICIENTS.shape[0]
    scale = (size - 1) / 2
    vector = wp.types.vector(length=5, dtype=wp.float64)

    def table(name, array):
        """Store constant polynomial coefficients once per module.

        Args:
            name: Native table identifier.
            array: Dense array of real coefficients.

        Returns:
            C++ declaration in row-major order.
        """
        literals = ",".join(format(float(v), ".17g") for v in array.ravel())
        return f"static constexpr double {name}[] = {{{literals}}};"

    source = (
        table("circle", data._CIRCLE)
        + table("hom", data._HOMOTHETIC)
        + table("basis", data.BASIS)
        + f"""
        const double x = (z[0]+1.0)*{scale}, u = (z[1]+1.0)*{scale};
        const int ix = x<=0 ? 0 : (x>={size - 1} ? {size - 2} : (int)x);
        const int iu = u<=0 ? 0 : (u>={size - 1} ? {size - 2} : (int)u);
        const int start = ix==0 ? 0 : (ix=={size - 2} ? {size - 4} : ix-1);
        const double t = x-ix, v = u-iu;
        wp::vec_t<5, double> result(0.0), du(0.0);
        double dx=0.0;
        // The two equal cavity coordinates give degree six in v.
        // Torsion also uses four cubic basis weights along the aspect axis.
        for (int j=0; j<4; ++j) {{
            const int b=ix*16+j;
            const double w=((basis[b+12]*t+basis[b+8])*t+basis[b+4])*t+basis[b];
            const double dw=(3.0*basis[b+12]*t+2.0*basis[b+8])*t+basis[b+4];
            double a=0.0, da=0.0, h=0.0, dh=0.0;
            for (int degree=6; degree>=0; --degree) {{
                const int row = iu*7+degree;
                da = da*v+a;
                dh = dh*v+h;
                a = a*v+circle[row*4+j];
                h = h*v+hom[row*{size}+start+j];
            }}
            result[j]=a;
            du[j]=da;
            result[4]+=w*h;
            du[4]+=w*dh;
            dx+=dw*h;
        }}
        """
    )
    adjoint = (
        source
        + f"""
        adj_z[0]+={scale}*dx*adj_ret[4];
        for (int j=0; j<5; ++j) adj_z[1]+={scale}*du[j]*adj_ret[j];
    """
    )

    @wp.func_native(source + "return result;", adj_snippet=adjoint)
    def limits(z: wp.vec2d) -> vector:
        """Evaluate restricted spline polynomials and their analytic adjoints.

        Args:
            z: Normalized log aspect and mean cavity log odds.

        Returns:
            Four circular shear values and one homothetic torsion value.
        """
        ...

    return limits


_limits = _limit_function()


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
    correction = _limits(wp.vec2d(z[0], mean))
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
    log_hom = correction[4]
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
