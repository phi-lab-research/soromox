"""Cowper shear and Saint-Venant torsion for concentric elliptical sections.

A harmonic Galerkin approximation satisfies the flexure/torsion equations in
material and imposes both free boundaries weakly. Outer Faber polynomials and
inner conformal modes keep the small dense system well conditioned. Geometry
is normalized before integration. These operations belong to section-property
preparation, not the time-stepping loop.
"""

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

# Fixed resolution shared with the native Warp implementation. Quadrant
# symmetry reduces boundary integration to [0, pi/2]. The weights include 4.
ELLIPSE_MODE_PAIRS = 64
ELLIPSE_QUADRATURE = 256
_nodes, _weights = np.polynomial.legendre.leggauss(ELLIPSE_QUADRATURE)
ELLIPSE_COSINES = tuple(np.cos((_nodes + 1) * np.pi / 4))
ELLIPSE_SINES = tuple(np.sin((_nodes + 1) * np.pi / 4))
ELLIPSE_WEIGHTS = tuple(_weights * np.pi)


def solid_ellipse_shear_factors(outer: Array, poisson_ratio: Array) -> Array:
    """Return Cowper factors along the two supplied material axes."""
    dimensions = jnp.asarray(outer)
    # Normalize to avoid powers of small dimensional lengths.
    dimensions = dimensions / jnp.max(dimensions, axis=-1, keepdims=True)
    a2 = dimensions**2
    b2 = a2[..., ::-1]
    nu = jnp.asarray(poisson_ratio)[..., None]
    return (
        12
        * (1 + nu)
        * a2
        * (3 * a2 + b2)
        / ((40 + 37 * nu) * a2**2 + (16 + 10 * nu) * a2 * b2 + nu * b2**2)
    )


def _boundary(outer, inner, boundary, orientation, torsion):
    """Evaluate normalized harmonic values and normal derivatives times ds."""
    cosine = jnp.asarray(ELLIPSE_COSINES, dtype=outer.dtype)
    sine = jnp.asarray(ELLIPSE_SINES, dtype=outer.dtype)
    x, y = boundary[0] * cosine, boundary[1] * sine
    nx, ny = orientation * boundary[1] * cosine, orientation * boundary[0] * sine
    z = x + 1j * y
    scale = 2 / (outer[0] + outer[1])
    ratio = (outer[0] - outer[1]) / (outer[0] + outer[1])
    p1 = scale * z
    dp1 = jnp.full_like(z, scale)

    def recurrence(state, unused):
        previous, current, dprevious, dcurrent = state
        following = p1 * current - ratio * previous
        dfollowing = dp1 * current + p1 * dcurrent - ratio * dprevious
        return (current, following, dcurrent, dfollowing), (following, dfollowing)

    _, (tail, dtail) = jax.lax.scan(
        recurrence,
        (jnp.full_like(z, 2), p1, jnp.zeros_like(z), dp1),
        None,
        length=2 * ELLIPSE_MODE_PAIRS - 1,
    )
    polynomial = jnp.concatenate((p1[None], tail), axis=0)
    derivative = jnp.concatenate((dp1[None], dtail), axis=0)
    start = 1 if torsion else 0
    polynomial, derivative = polynomial[start::2].T, derivative[start::2].T
    powers = jnp.arange(2 if torsion else 1, 2 * ELLIPSE_MODE_PAIRS + 1, 2)
    if orientation < 0:
        # On the cavity contour the conformal map is exactly exp(-i theta).
        root = inner[1] * cosine + 1j * inner[0] * sine
        q = cosine - 1j * sine
    else:
        root = z * jnp.sqrt(1 - (inner[0] ** 2 - inner[1] ** 2) / z**2)
        q = (inner[0] + inner[1]) / (z + root)
    inverse = q[:, None] ** powers
    dinverse = -powers * inverse / root[:, None]
    values = jnp.concatenate((polynomial, inverse), axis=-1)
    derivatives = jnp.concatenate((derivative, dinverse), axis=-1)
    if torsion:
        h, gx, gy = values.imag, derivatives.imag, derivatives.real
    else:
        h, gx, gy = values.real, derivatives.real, -derivatives.imag
    return x, y, nx, ny, h, gx * nx[:, None] + gy * ny[:, None]


def _integrals(outer, inner, torsion):
    size = 2 * ELLIPSE_MODE_PAIRS
    g = jnp.zeros((size, size), dtype=outer.dtype)
    rhs = jnp.zeros((size, 2), dtype=outer.dtype)
    moment = jnp.zeros(size, dtype=outer.dtype)
    weights = jnp.asarray(ELLIPSE_WEIGHTS, dtype=outer.dtype)
    for boundary, orientation in ((outer, 1), (inner, -1)):
        x, y, nx, ny, h, dn = _boundary(outer, inner, boundary, orientation, torsion)
        weighted = h.T * weights
        g = g + weighted @ dn
        if torsion:
            rhs = rhs.at[:, 0].add(weighted @ (y * nx - x * ny))
        else:
            rhs = rhs + weighted @ jnp.stack(
                (x**2 * nx, (x**2 - y**2) * nx / 2 + x * y * ny), axis=-1
            )
            moment = moment + weighted @ (x**2 * nx / 2) - (dn.T * weights) @ (x**3 / 6)
    g = (g + g.T) / 2
    diagonal = jnp.sqrt(jnp.diag(g))
    coefficients = (
        jnp.linalg.solve(
            g / diagonal[:, None] / diagonal[None, :], rhs / diagonal[:, None]
        )
        / diagonal[:, None]
    )
    if torsion:
        return rhs[:, 0] @ coefficients[:, 0]
    integrals = moment @ coefficients
    a, b = outer
    ai, bi = inner
    return integrals.at[0].add(-jnp.pi * (a**5 * b - ai**5 * bi) / 24)


def _single_shear(outer, inner, nu):
    length = jnp.sqrt(outer[0] * outer[1])
    outer, inner = outer / length, inner / length
    area = jnp.pi * (outer[0] * outer[1] - inner[0] * inner[1])
    moments = jnp.pi / 4 * (outer**3 * outer[::-1] - inner**3 * inner[::-1])
    integrals = jnp.stack(
        (_integrals(outer, inner, False), _integrals(outer[::-1], inner[::-1], False))
    ) @ jnp.array([1, nu])
    factors = (
        2
        * (1 + nu)
        * moments**2
        / (area * integrals - nu / 2 * moments * (moments - moments[::-1]))
    )
    return length**2 * area * factors


def _single_torsion(outer, inner):
    length = jnp.sqrt(outer[0] * outer[1])
    outer, inner = outer / length, inner / length
    polar = jnp.pi / 4 * jnp.sum(outer**3 * outer[::-1] - inner**3 * inner[::-1])
    return length**4 * (polar - _integrals(outer, inner, True))


@jax.jit
def elliptical_shear_areas(outer: Array, inner: Array | None, nu: Array) -> Array:
    """Return Cowper effective areas; the hollow cavity must be strictly nested."""
    outer = jnp.asarray(outer, dtype=float)
    nu = jnp.asarray(nu, dtype=outer.dtype)
    if inner is None:
        return (jnp.pi * outer[..., 0] * outer[..., 1])[
            ..., None
        ] * solid_ellipse_shear_factors(outer, nu)
    inner = jnp.asarray(inner, dtype=outer.dtype)
    shape = jnp.broadcast_shapes(outer.shape[:-1], inner.shape[:-1], nu.shape)
    o = jnp.broadcast_to(outer, (*shape, 2)).reshape(-1, 2)
    i = jnp.broadcast_to(inner, (*shape, 2)).reshape(-1, 2)
    n = jnp.broadcast_to(nu, shape).reshape(-1)
    return jax.vmap(_single_shear)(o, i, n).reshape(*shape, 2)


@jax.jit
def elliptical_torsion(outer: Array, inner: Array | None) -> Array:
    """Return the Saint-Venant constant, independently of rotational inertia."""
    outer = jnp.asarray(outer, dtype=float)
    if inner is None:
        return (
            jnp.pi
            * outer[..., 0] ** 3
            * outer[..., 1] ** 3
            / jnp.sum(outer**2, axis=-1)
        )
    inner = jnp.asarray(inner, dtype=outer.dtype)
    shape = jnp.broadcast_shapes(outer.shape[:-1], inner.shape[:-1])
    o = jnp.broadcast_to(outer, (*shape, 2)).reshape(-1, 2)
    i = jnp.broadcast_to(inner, (*shape, 2)).reshape(-1, 2)
    return jax.vmap(_single_torsion)(o, i).reshape(shape)
