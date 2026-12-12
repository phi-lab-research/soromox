"""Local cubic spline representation of normalized elliptical section solutions."""

from importlib.resources import files

import jax
import jax.numpy as jnp
import numpy as np

from soromox.utils._spline import uniform_cubic_basis

LOG_ASPECT = float(np.log(5.2))
LOG_ODDS = float(np.log(199.0))
with (
    files(__package__).joinpath("_ellipse_surrogate.npz").open("rb") as stream,
    np.load(stream) as data,
):
    COEFFICIENTS, KNOTS = data["coefficients"], data["knots"]
COEFFICIENTS.setflags(write=False)
KNOTS.setflags(write=False)
STARTS, BASIS = uniform_cubic_basis(COEFFICIENTS.shape[0])


def _restriction_coefficients():
    """Restrict the cubic spline to equal cavity fractions for limit corrections.

    Returns:
        Piecewise polynomial coefficients for circular shear and for torsion
        when both cavity fractions are equal.
    """
    # On the diagonal the two cavity coordinates share a cell and parameter.
    # Multiplying their cubic weights gives a degree-six polynomial in that
    # parameter. Contract those weights once, leaving the aspect axis free.
    n = COEFFICIENTS.shape[0]
    diagonal = np.zeros((n - 1, 7, n, 5))
    for cell, start in enumerate(STARTS):
        for i in range(4):
            for j in range(4):
                product = np.convolve(BASIS[cell, :, i], BASIS[cell, :, j])
                diagonal[cell] += (
                    product[:, None, None] * COEFFICIENTS[:, start + i, start + j, :]
                )
    # A circle has zero log aspect, at the central node of the odd grid.
    mid = (n - 1) // 2
    start = STARTS[mid]
    circle = np.einsum(
        "cpio,i->cpo", diagonal[:, :, start : start + 4, :4], BASIS[mid, 0]
    )
    return circle, diagonal[..., 4].copy()


_CIRCLE, _HOMOTHETIC = _restriction_coefficients()


def _cell(z):
    """Locate normalized coordinates on the uniform interpolation grid.

    Args:
        z: Scalar or vector of normalized spline coordinates.

    Returns:
        Interval indices and local coordinates in the selected intervals.
    """
    n = COEFFICIENTS.shape[0]
    coordinate = (z + 1) * ((n - 1) / 2)
    cell = jnp.clip(jnp.floor(coordinate).astype(jnp.int32), 0, n - 2)
    return cell, coordinate - cell


def _evaluate(z, mean):
    """Evaluate the section spline and both analytical limit corrections.

    Args:
        z: Normalized log aspect and cavity log odds.
        mean: Mean of the two normalized cavity coordinates.

    Returns:
        Five logarithmic properties, four circular shear values and the
        homothetic torsion value, all in logarithmic units.
    """
    cell, t = _cell(z)
    t = t[:, None]
    basis = jnp.asarray(BASIS, dtype=z.dtype)[cell]
    weights = ((basis[:, 3] * t + basis[:, 2]) * t + basis[:, 1]) * t + basis[:, 0]
    starts = jnp.asarray(STARTS)[cell]
    indices = starts[:, None] + jnp.arange(4)
    coefficients = jnp.asarray(COEFFICIENTS, dtype=z.dtype)[
        indices[0, :, None, None], indices[1, None, :, None], indices[2, None, None, :]
    ]
    logs = jnp.einsum("i,j,k,ijkp->p", weights[0], weights[1], weights[2], coefficients)
    interval, u = _cell(mean)
    powers = jnp.stack([u**i for i in range(7)])
    circle = powers @ jnp.asarray(_CIRCLE, dtype=z.dtype)[interval]
    torsion = jax.lax.dynamic_slice(
        jnp.asarray(_HOMOTHETIC, dtype=z.dtype),
        (interval, jnp.int32(0), starts[0]),
        (1, 7, 4),
        allow_negative_indices=False,
    )[0]
    return logs, circle, powers @ torsion @ weights[0]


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
    mean = (z[1] + z[2]) / 2
    f = jax.nn.sigmoid(LOG_ODDS * mean)
    logs, circle, log_hom = _evaluate(z, mean)
    ratio_term = (1 + f * f) ** 2
    k0 = 6 * ratio_term / (7 * ratio_term + 20 * f * f)
    kh = 9 * ratio_term / (10 * ratio_term + 26 * f * f)
    shear = jnp.exp(logs[:4] - circle + jnp.log(jnp.array([k0, k0, kh, kh])))
    d0 = 1 / shear[:2]
    d1 = 2 * (1.5 / shear[2:] - d0)
    k = (1 + nu) / (d0 + nu * d1)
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


def _independent_values(outer, inner, nu):
    """Evaluate every section with independent dimensions.

    Args:
        outer: Outer axes for each section, shape (N, 2).
        inner: Inner axes in the same order, shape (N, 2).
        nu: Poisson ratios, shape (N,).

    Returns:
        Shear factors and normalized torsion for each row.
    """
    return jax.lax.platform_dependent(
        outer,
        inner,
        nu,
        cpu=lambda a, b, v: jax.lax.map(
            lambda args: values(*args), (a, b, v), batch_size=32
        ),
        default=jax.vmap(values),
    )


@jax.custom_jvp
def batch_values(outer, inner, nu):
    """Reuse the normalized solution for geometrically similar sections.

    Args:
        outer: Outer axes for each section, shape (N, 2).
        inner: Inner axes in the same order, shape (N, 2).
        nu: Poisson ratios, shape (N,).

    Returns:
        Shear factors and normalized torsion for each row.
    """
    count = outer.shape[0]
    if count < 2:
        return jax.vmap(values)(outer, inner, nu)
    # Allow roundoff from scaling each dimension by the same length.
    ratio = outer[:, 0:1] / outer[0, 0]
    tol = 8 * jnp.finfo(outer.dtype).eps
    similar = (
        jnp.all(jnp.abs(outer[:, 1:] - ratio * outer[0, 1]) <= tol * outer[:, 1:])
        & jnp.all(jnp.abs(inner - ratio * inner[0]) <= tol * inner)
        & jnp.all(nu == nu[0])
    )

    def shared():
        """Broadcast the dimensionless response of one representative."""
        factors, torsion = values(outer[0], inner[0], nu[0])
        return jnp.broadcast_to(factors, (count, 2)), jnp.broadcast_to(
            torsion, (count,)
        )

    return jax.lax.cond(similar, shared, lambda: _independent_values(outer, inner, nu))


@batch_values.defjvp
def _batch_jvp(primals, tangents):
    """Differentiate each section independently even at coincident shapes.

    Args:
        primals: Outer and inner axes and Poisson ratios.
        tangents: Perturbations of the three batched inputs.

    Returns:
        Normalized values and their directional derivatives.
    """
    return jax.jvp(_independent_values, primals, tangents)
