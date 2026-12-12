"""Compact Chebyshev representation of normalized elliptical section solutions."""

from importlib.resources import files

import jax
import jax.numpy as jnp
import numpy as np

ORDER = 33
LOG_ASPECT = float(np.log(5.2))
LOG_ODDS = float(np.log(199.0))
with (
    files(__package__).joinpath("_ellipse_surrogate.npz").open("rb") as stream,
    np.load(stream) as data,
):
    FIRST, MIDDLE, LAST, CIRCLE, HOMOTHETIC = (
        data[k] for k in ["first", "middle", "last", "circle", "homothetic"]
    )
for array in (FIRST, MIDDLE, LAST, CIRCLE, HOMOTHETIC):
    array.setflags(write=False)


def _polynomial(z, coefficients):
    """Evaluate vector Chebyshev series using a scalar recurrence and contraction.

    Args:
        z: Normalized scalar polynomial coordinate.
        coefficients: Coefficients with polynomial degree on the first axis.

    Returns:
        Polynomial values with the trailing coefficient shape.
    """
    c = jnp.asarray(coefficients, dtype=z.dtype)

    def step(state, unused):
        """Advance a scalar Chebyshev recurrence.

        Args:
            state: Previous and current Chebyshev polynomial values.
            unused: Unused scan input.

        Returns:
            Updated state and the next polynomial value.
        """
        previous, current = state
        following = 2 * z * current - previous
        return (current, following), following

    _, tail = jax.lax.scan(step, (jnp.ones_like(z), z), None, length=c.shape[0] - 2)
    basis = jnp.concatenate((jnp.stack((jnp.ones_like(z), z)), tail))
    return jnp.tensordot(basis, c, axes=1)


def _raw(z):
    """Contract three polynomial factors into five logarithmic section values.

    Args:
        z: Normalized polynomial coordinate, scalar or three-vector as applicable.

    Returns:
        Five logarithms: both shear factors at nu=0 and 0.5, and J/(a*b)^2.
    """
    first = _polynomial(z[0], FIRST)
    middle = _polynomial(z[1], MIDDLE.transpose(1, 0, 2))
    last = _polynomial(z[2], LAST.transpose(1, 0, 2))
    return first @ middle @ last


def values(outer, inner, nu):
    """Return two Cowper shear factors and the area-normalized torsion constant.

    Args:
        outer: Outer ellipse semiaxes in consistent length units.
        inner: Nested cavity semiaxes in the same axis order and units.
        nu: Poisson ratio for the Cowper shear reduction.

    Returns:
        Two shear factors and normalized torsion, as a tuple in JAX or three-vector in Warp.
    """
    fractions = jnp.clip(inner / outer, 0.005, 0.995)
    log_aspect = jnp.clip(jnp.log(outer[0] / outer[1]), -LOG_ASPECT, LOG_ASPECT)
    z = jnp.concatenate(
        (
            jnp.array([log_aspect / LOG_ASPECT]),
            jnp.log(fractions / (1 - fractions)) / LOG_ODDS,
        )
    )
    logs = (
        _raw(z) + _raw(jnp.array([-z[0], z[2], z[1]]))[jnp.array([1, 0, 3, 2, 4])]
    ) / 2
    mean = (z[1] + z[2]) / 2
    f = jax.nn.sigmoid(LOG_ODDS * mean)
    circle = _polynomial(mean, CIRCLE)
    ratio_term = (1 + f * f) ** 2
    k0 = 6 * ratio_term / (7 * ratio_term + 20 * f * f)
    kh = 9 * ratio_term / (10 * ratio_term + 26 * f * f)
    shear = jnp.exp(logs[:4] - circle + jnp.log(jnp.array([k0, k0, kh, kh])))
    d0 = 1 / shear[:2]
    d1 = 2 * (1.5 / shear[2:] - d0)
    k = (1 + nu) / (d0 + nu * d1)
    hom = _polynomial(mean, HOMOTHETIC.T)
    log_hom = _polynomial(z[0], hom)
    j0 = jnp.pi / (2 * jnp.cosh(log_aspect)) * (1 - f**4)
    torsion = j0 * jnp.exp(logs[4] - log_hom)
    return k, torsion


def weight(outer, inner):
    """Return a smooth weight that confines interpolation to its training box.

    Args:
        outer: Outer ellipse semiaxes in consistent length units.
        inner: Nested cavity semiaxes in the same axis order and units.

    Returns:
        Smooth weight in [0, 1], with flat endpoint derivatives.
    """
    fraction = inner / outer
    aspect = jnp.maximum(outer[0] / outer[1], outer[1] / outer[0])

    def ramp(x):
        """Return a smooth bounded transition.

        Args:
            x: Unclamped transition coordinate.

        Returns:
            Cubic transition clamped to [0, 1].
        """
        t = jnp.clip(x, 0, 1)
        return t * t * (3 - 2 * t)

    return ramp((5.2 - aspect) / 0.2) * jnp.prod(
        ramp((fraction - 0.005) / 0.005) * ramp((0.995 - fraction) / 0.005)
    )
