"""Shared cross-section profiles, geometry, and elliptical section mechanics."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from soromox.systems.components import _ellipse_reduction as ellipse_reduction
from soromox.systems.components import _ellipse_surrogate as ellipse_surrogate
from soromox.systems.params import BaseSystemParams, _as_eager_numpy

__all__ = [
    "CrossSectionGeometry",
    "CrossSectionParams",
    "LinearProfile",
    "ProfileType",
    "evaluate_profile",
    "section_properties",
    "section_inner_dimensions",
]


# Shared harmonic spaces and quadrature for JAX and native Warp.
ELLIPSE_MODE_PAIRS = ellipse_reduction.MODE_PAIRS
ELLIPSE_QUADRATURE = ellipse_reduction.QUADRATURE
ELLIPSE_COSINES, ELLIPSE_SINES, ELLIPSE_WEIGHTS = ellipse_reduction.QUADRATURE_DATA


class CrossSectionGeometry(IntEnum):
    """Supported cross-section boundary families."""

    CIRCULAR = 0
    RECTANGULAR = 1
    ELLIPTICAL = 2


ProfileType = Literal["constant", "linear"]


@dataclass(frozen=True)
class LinearProfile:
    """A scalar cross-section dimension varying linearly along a link.

    Attributes:
        base: Dimension at normalized arc length zero.
        tip: Dimension at normalized arc length one.
    """

    base: float
    tip: float

    def __post_init__(self) -> None:
        """Validate the endpoint dimensions.

        Returns:
            None. The immutable profile retains its supplied endpoints.

        Raises:
            ValueError: If either endpoint is nonfinite or not strictly positive.
        """
        values = _as_eager_numpy([self.base, self.tip])
        valid = bool(np.all(np.isfinite(values) & (values > 0.0)))
        if not valid:
            raise ValueError(
                "LinearProfile base and tip must be finite and strictly positive."
            )


class CrossSectionParams(BaseSystemParams):
    """Batched dynamic cross-section coefficients.

    Static geometry, profile kinds, and coefficient names live in each system's
    structure. Rows are zero-padded to the largest coefficient count in the
    model.

    Attributes:
        coefficients: Cross-section coefficients with shape
            ``(num_links, max_num_coefficients)``. Each row contains the
            coefficients required by that link's static geometry and profile
            declarations: outer dimensions followed by a wall-thickness profile or two
                explicit
            inner semiaxis profiles, then zero padding when necessary.
    """

    coefficients: Array

    def __check_init__(self) -> None:
        """Normalize coefficient storage and validate the parameter object.

        Returns:
            None. Coefficients are stored as a JAX array and checked for valid shape and
            values.
        """
        object.__setattr__(self, "coefficients", jnp.asarray(self.coefficients))
        self.validate_for_update()

    def _normalize_replacement(self, name: str, value: object) -> object:
        """Normalize a replacement coefficient field.

        Args:
            name: Parameter field being replaced.
            value: Replacement value supplied by the caller.

        Returns:
            A JAX array for coefficients, or the unchanged value for another field.
        """
        if name == "coefficients":
            return jnp.asarray(value)
        return value

    def validate_structure(self) -> None:
        """Validate the batched cross-section coefficient array shape.

        Returns:
            None.

        Raises:
            ValueError: If ``coefficients`` is not a nonempty two-dimensional
                array.
        """
        coefficients = jnp.asarray(self.coefficients)
        if coefficients.ndim != 2:
            raise ValueError(
                "cross-section coefficients must have shape "
                "(num_links, max_num_coefficients)."
            )
        if coefficients.shape[0] < 1 or coefficients.shape[1] < 1:
            raise ValueError("cross-section coefficients must be non-empty.")

    def validate_values(self) -> None:
        """Validate concrete coefficient domains without JAX compilation.

        Returns:
            None. Raises ValueError for nonfinite or negative coefficients,
            or for links with no positive section dimension.
        """
        coefficients = _as_eager_numpy(self.coefficients)
        finite_and_nonnegative = bool(
            np.all(np.isfinite(coefficients) & (coefficients >= 0.0))
        )
        positive_per_link = bool(np.all(np.any(coefficients > 0.0, axis=1)))
        if not finite_and_nonnegative:
            raise ValueError(
                "cross-section coefficients must be finite and nonnegative."
            )
        if not positive_per_link:
            raise ValueError(
                "cross-section coefficients must contain a positive dimension "
                "for every link."
            )


def evaluate_profile(
    coefficients: Array,
    profile_type: ProfileType,
    normalized_arclength: Array,
) -> Array:
    """Evaluate a cross-section profile at normalized arc-length positions.

    Args:
        coefficients: Coefficients for one profile. A constant profile uses
            the first entry; a linear profile uses ``[base, tip]``.
        profile_type: Either ``"constant"`` or ``"linear"``.
        normalized_arclength: Scalar or array of positions measured from zero
            at the link base to one at the link tip.

    Returns:
        Profile values with the same shape as ``normalized_arclength``.

    Raises:
        ValueError: If ``profile_type`` is not supported.
    """
    coefficients = jnp.asarray(coefficients)
    x = jnp.asarray(normalized_arclength)
    if profile_type == "constant":
        return jnp.broadcast_to(coefficients[0], x.shape)
    if profile_type == "linear":
        return coefficients[0] + x * (coefficients[1] - coefficients[0])
    raise ValueError(f"Unknown cross-section profile type {profile_type!r}.")


def section_properties(
    geometry: CrossSectionGeometry | int,
    dimensions: Array,
    inner_dimensions: Array | None = None,
) -> tuple[Array, Array, Array, Array]:
    """Return ``(I_x, I_y, I_z, area)`` for a centred solid or hollow section.

    The material-frame x-axis is longitudinal. Rectangular dimensions are
    ordered ``[height, width]``, spanning local y and z respectively. Elliptical
    dimensions are ordered ``[semi_major, semi_minor]``, also along y and z.

    Args:
        geometry: Cross-section family, supplied as a
            :class:`CrossSectionGeometry` value or its integer value.
        dimensions: Geometry dimensions. Circular sections use ``[radius]``;
            rectangular sections use ``[height, width]``; elliptical sections
            use ``[semi_major, semi_minor]``.
        inner_dimensions: Optional cavity dimensions in the same order. The
            caller validates that the cavity lies inside the outer boundary.

    Returns:
        A tuple ``(I_x, I_y, I_z, area)`` containing the polar second moment
        about the longitudinal material x-axis, the transverse second moments,
        and the section area.

    Raises:
        ValueError: If ``geometry`` does not identify a supported section.
    """
    if inner_dimensions is not None:
        outer = section_properties(geometry, dimensions)
        inner = section_properties(geometry, inner_dimensions)
        return tuple(a - b for a, b in zip(outer, inner, strict=True))
    dimensions = jnp.asarray(dimensions)
    geometry = CrossSectionGeometry(int(geometry))
    if geometry == CrossSectionGeometry.CIRCULAR:
        radius = dimensions[..., 0]
        area = jnp.pi * radius**2
        transverse = jnp.pi * radius**4 / 4.0
        polar = 2.0 * transverse
        return polar, transverse, transverse, area
    if geometry == CrossSectionGeometry.RECTANGULAR:
        height, width = dimensions[..., 0], dimensions[..., 1]
        area = height * width
        i_y = height * width**3 / 12.0
        i_z = width * height**3 / 12.0
        return i_y + i_z, i_y, i_z, area
    semi_major, semi_minor = dimensions[..., 0], dimensions[..., 1]
    area = jnp.pi * semi_major * semi_minor
    i_y = jnp.pi * semi_major * semi_minor**3 / 4.0
    i_z = jnp.pi * semi_major**3 * semi_minor / 4.0
    return i_y + i_z, i_y, i_z, area


def section_inner_dimensions(
    geometry: CrossSectionGeometry | int,
    outer_dimensions: Array,
    wall_thickness: Array,
) -> Array:
    """Derive a centred cavity from the outer dimensions and wall parameter.

    Args:
        geometry: Circular, rectangular or elliptical boundary family.
        outer_dimensions: Outer dimensions in the last axis [m].
        wall_thickness: Wall parameter at each section [m]. For ellipses,
            subtract it from both semiaxes; the resulting elliptical cavity
            approximates, but does not give, constant normal wall thickness.

    Returns:
        Inner dimensions with the same shape as the outer dimensions. Callers
        must validate positive wall thickness and positive resulting dimensions.
    """
    geometry = CrossSectionGeometry(geometry)
    factor = 2 if geometry == CrossSectionGeometry.RECTANGULAR else 1
    return (
        jnp.asarray(outer_dimensions) - factor * jnp.asarray(wall_thickness)[..., None]
    )


def validate_section_profiles(
    geometry: CrossSectionGeometry | int,
    profile_types: tuple[ProfileType, ...],
    parameter_counts: tuple[int, ...],
    *,
    hollow: bool = False,
) -> None:
    """Validate outer profiles and optional cavity profiles.

    Args:
        geometry: Cross-section family as an enum or integer value.
        profile_types: Profile kinds in packed dimension order.
        parameter_counts: Number of coefficients for each profile. Constants use one and
            linear profiles use two.
        hollow: Whether a wall profile or two explicit elliptical inner-axis profiles
            follow the outer dimensions.

    Returns:
        None. Valid profile declarations are left unchanged.

    Raises:
        TypeError: If hollow is not a boolean.
        ValueError: If the geometry, number of profiles, or coefficient counts are
            inconsistent.
    """
    geometry = CrossSectionGeometry(geometry)
    if not isinstance(hollow, bool):
        raise TypeError("hollow must be a boolean.")
    expected = (1 if geometry == CrossSectionGeometry.CIRCULAR else 2) + int(hollow)
    allowed = {expected}
    if geometry == CrossSectionGeometry.ELLIPTICAL and hollow:
        allowed.add(4)
    if len(profile_types) not in allowed or len(parameter_counts) != len(profile_types):
        raise ValueError(
            f"Cross section requires {sorted(allowed)} dimension/cavity profiles."
        )
    for kind, count in zip(profile_types, parameter_counts, strict=True):
        if kind not in ("constant", "linear") or count != (
            1 if kind == "constant" else 2
        ):
            raise ValueError(
                "Cross-section profile kinds and coefficient counts must agree."
            )


def evaluate_section_dimensions(
    geometry: CrossSectionGeometry | int,
    coefficients: Array,
    profile_types: tuple[ProfileType, ...],
    parameter_counts: tuple[int, ...],
    points: Array,
    *,
    hollow: bool = False,
) -> tuple[Array, Array | None]:
    """Evaluate physical section boundaries from packed dimension profiles.

    Args:
        geometry: Cross-section family.
        coefficients: Outer dimensions, followed by one wall profile or, for
            explicit elliptical cavities, two inner-axis profiles.
        profile_types: Static profile kinds in coefficient order.
        parameter_counts: Number of coefficients per profile.
        points: Normalized reference coordinates in [0, 1], scalar or array.
        hollow: Whether wall or inner-axis profiles define a cavity.

    Returns:
        Outer and optional inner dimension arrays, with dimensions on the last
        axis. Solid sections return None for their inner dimensions.
    """
    values, start = [], 0
    for kind, count in zip(profile_types, parameter_counts, strict=True):
        values.append(
            evaluate_profile(coefficients[start : start + count], kind, points)
        )
        start += count
    dimensions = jnp.stack(values, axis=-1)
    if not hollow:
        return dimensions, None
    if geometry == CrossSectionGeometry.ELLIPTICAL and len(profile_types) == 4:
        return dimensions[..., :2], dimensions[..., 2:]
    outer, wall = dimensions[..., :-1], dimensions[..., -1]
    return outer, section_inner_dimensions(geometry, outer, wall)


def solid_ellipse_shear_factors(outer: Array, poisson_ratio: Array) -> Array:
    """Compute Cowper shear factors for solid ellipses.

    Args:
        outer: Outer semiaxes along material y/z, shape (..., 2), in metres.
        poisson_ratio: Elastic Poisson ratio, broadcastable over the section batch.

    Returns:
        Dimensionless factors along y/z, with the broadcast batch shape followed by size
        two.
    """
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


def _ellipse_boundary_modes(
    outer, inner, boundary, orientation, torsion, *, fast=False
):
    """Evaluate harmonic modes on one normalized elliptical boundary.

    Args:
        outer: Normalized outer semiaxes along the two transverse axes, shape (2,).
        inner: Strictly nested normalized cavity semiaxes, shape (2,).
        boundary: Semiaxes of the boundary being integrated, shape (2,).
        orientation: Material-outward normal sign: +1 outside or -1 at the cavity.
        torsion: Whether to use imaginary even modes for torsion instead of real odd
            flexure modes.
        fast: Use the four-mode trial space for nearly uniform thin walls.

    Returns:
        Tuple (x, y, nx, ny, h, dn). Coordinates and normal components multiplied by
        ds/dtheta have shape (nodes,). Mode values h and weighted normal derivatives
        have shape (nodes, modes): (12, 4) for fast and (96, 16) for general evaluation.
        Here x/y denote transverse coordinates.
    """
    pairs = ellipse_reduction.FAST_MODE_PAIRS if fast else ELLIPSE_MODE_PAIRS
    quadrature = (
        ellipse_reduction.FAST_QUADRATURE_DATA
        if fast
        else ellipse_reduction.QUADRATURE_DATA
    )
    cosine = jnp.asarray(quadrature[0], dtype=outer.dtype)
    sine = jnp.asarray(quadrature[1], dtype=outer.dtype)
    x, y = boundary[0] * cosine, boundary[1] * sine
    nx, ny = orientation * boundary[1] * cosine, orientation * boundary[0] * sine
    z = x + 1j * y
    scale = 2 / (outer[0] + outer[1])
    ratio = (outer[0] - outer[1]) / (outer[0] + outer[1])
    p1 = scale * z
    dp1 = jnp.full_like(z, scale)

    def recurrence(state, unused):
        """Advance the Faber polynomial and its coordinate derivative.

        Args:
            state: Previous and current polynomial values followed by their derivatives,
                each a complex array at the quadrature nodes.
            unused: Unused scan input. The recurrence depends only on its carried state.

        Returns:
            Updated four-array state and the new polynomial/derivative pair recorded by
            jax.lax.scan.
        """
        previous, current, dprevious, dcurrent = state
        following = p1 * current - ratio * previous
        dfollowing = dp1 * current + p1 * dcurrent - ratio * dprevious
        return (current, following, dcurrent, dfollowing), (following, dfollowing)

    _, (tail, dtail) = jax.lax.scan(
        recurrence,
        (jnp.full_like(z, 2), p1, jnp.zeros_like(z), dp1),
        None,
        length=2 * pairs - 1,
        unroll=fast,
    )
    polynomial = jnp.concatenate((p1[None], tail), axis=0)
    derivative = jnp.concatenate((dp1[None], dtail), axis=0)
    start = 1 if torsion else 0
    polynomial, derivative = polynomial[start::2].T, derivative[start::2].T
    powers = jnp.arange(2 if torsion else 1, 2 * pairs + 1, 2)
    if orientation < 0:
        # On the cavity contour the conformal map is exactly exp(-i theta).
        root = inner[1] * cosine + 1j * inner[0] * sine
        q = cosine - 1j * sine
    else:
        root = z * jnp.sqrt(1 - (inner[0] ** 2 - inner[1] ** 2) / z**2)
        q = (inner[0] + inner[1]) / (z + root)
    first = q * q if torsion else q
    step = q * q

    def inverse_recurrence(current, unused):
        """Advance selected integer powers without complex logarithms.

        Args:
            current: Current selected complex integer power.
            unused: Unused scan input.

        Returns:
            Next selected power as both scan state and recorded output.
        """
        following = current * step
        return following, following

    _, tail = jax.lax.scan(
        inverse_recurrence, first, None, length=pairs - 1, unroll=fast
    )
    inverse = jnp.concatenate((first[None], tail), axis=0).T
    dinverse = -powers * inverse / root[:, None]
    values = jnp.concatenate((polynomial, inverse), axis=-1)
    derivatives = jnp.concatenate((derivative, dinverse), axis=-1)
    if torsion:
        h, gx, gy = values.imag, derivatives.imag, derivatives.real
    else:
        h, gx, gy = values.real, derivatives.real, -derivatives.imag
    dn = gx * nx[:, None] + gy * ny[:, None]
    if not fast:
        basis = jnp.asarray(
            ellipse_reduction.TORSION_BASIS
            if torsion
            else ellipse_reduction.SHEAR_BASIS,
            dtype=outer.dtype,
        )
        h, dn = h @ basis, dn @ basis
    return x, y, nx, ny, h, dn


def _ellipse_warping_integrals(outer, inner, torsion, *, fast=False):
    """Assemble and solve the normalized elliptical warping problem.

    Args:
        outer: Normalized outer semiaxes, shape (2,).
        inner: Strictly nested normalized cavity semiaxes, shape (2,).
        torsion: Select torsional warping when true or flexural warping when false.
        fast: Select the small trial space instead of the reduced general space.

    Returns:
        For torsion, a scalar warping correction to the normalized polar moment. For
        shear, a size-two array of constant and Poisson-dependent coefficients of the
        warping moment.
    """
    size = (
        2 * ellipse_reduction.FAST_MODE_PAIRS
        if fast
        else ellipse_reduction.REDUCED_SIZE
    )
    g = jnp.zeros((size, size), dtype=outer.dtype)
    rhs = jnp.zeros((size, 2), dtype=outer.dtype)
    moment = jnp.zeros(size, dtype=outer.dtype)
    weights = jnp.asarray(
        ellipse_reduction.FAST_QUADRATURE_DATA[2] if fast else ELLIPSE_WEIGHTS,
        dtype=outer.dtype,
    )
    for boundary, orientation in ((outer, 1), (inner, -1)):
        x, y, nx, ny, h, dn = _ellipse_boundary_modes(
            outer, inner, boundary, orientation, torsion, fast=fast
        )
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
        jax.scipy.linalg.solve(
            g / diagonal[:, None] / diagonal[None, :],
            rhs / diagonal[:, None],
            assume_a="pos",
        )
        / diagonal[:, None]
    )
    if torsion:
        return rhs[:, 0] @ coefficients[:, 0]
    integrals = moment @ coefficients
    a, b = outer
    ai, bi = inner
    return integrals.at[0].add(-jnp.pi * (a**5 * b - ai**5 * bi) / 24)


def _hollow_ellipse_shear_areas(outer, inner, nu, *, fast=False):
    """Compute both effective shear areas for one hollow ellipse.

    Args:
        outer: Outer semiaxes along material y/z, shape (2,), in metres.
        inner: Positive, strictly nested cavity semiaxes in the same order, in metres.
        nu: Elastic Poisson ratio for Cowper reduction.
        fast: Select the small trial space.

    Returns:
        Effective shear areas along y/z, shape (2,), in square metres.
    """
    length = jnp.sqrt(outer[0] * outer[1])
    outer, inner = outer / length, inner / length
    area = jnp.pi * (outer[0] * outer[1] - inner[0] * inner[1])
    moments = jnp.pi / 4 * (outer**3 * outer[::-1] - inner**3 * inner[::-1])
    integrals = jnp.stack(
        (
            _ellipse_warping_integrals(outer, inner, False, fast=fast),
            _ellipse_warping_integrals(outer[::-1], inner[::-1], False, fast=fast),
        )
    ) @ jnp.array([1, nu])
    factors = (
        2
        * (1 + nu)
        * moments**2
        / (area * integrals - nu / 2 * moments * (moments - moments[::-1]))
    )
    return length**2 * area * factors


def _hollow_ellipse_torsion(outer, inner, *, fast=False):
    """Compute Saint-Venant torsion for one hollow ellipse.

    Args:
        outer: Outer semiaxes along material y/z, shape (2,), in metres.
        inner: Positive, strictly nested cavity semiaxes in the same order, in metres.
        fast: Select the small trial space.

    Returns:
        Scalar torsion constant in metres to the fourth power.
    """
    length = jnp.sqrt(outer[0] * outer[1])
    outer, inner = outer / length, inner / length
    polar = jnp.pi / 4 * jnp.sum(outer**3 * outer[::-1] - inner**3 * inner[::-1])
    return length**4 * (
        polar - _ellipse_warping_integrals(outer, inner, True, fast=fast)
    )


def _ellipse_fast_weight(outer, inner):
    """Smoothly select the small trial space for mildly elliptical thin tubes.

    Args:
        outer: Outer semiaxes with final dimension two.
        inner: Strictly nested inner semiaxes with the same shape.

    Returns:
        Weight in [0, 1], with zero first derivative at both endpoints.
    """

    def ramp(x):
        """Clamp a cubic transition with flat endpoint derivatives.

        Args:
            x: Unclamped transition coordinate.

        Returns:
            Cubic transition clamped to [0, 1].
        """
        x = jnp.clip(x, 0, 1)
        return x * x * (3 - 2 * x)

    aspect = jnp.maximum(outer[..., 0] / outer[..., 1], outer[..., 1] / outer[..., 0])
    cavity_aspect = jnp.maximum(
        inner[..., 0] / inner[..., 1], inner[..., 1] / inner[..., 0]
    )
    fraction = inner / outer
    contrast = (fraction[..., 0] - fraction[..., 1]) / (2 - jnp.sum(fraction, axis=-1))
    ellipticity = (outer[..., 0] - outer[..., 1]) / jnp.sum(outer, axis=-1)
    mismatch = jnp.abs(contrast - ellipticity)
    return (
        ramp((2 - aspect) / 0.2)
        * ramp((2 - cavity_aspect) / 0.2)
        * ramp((fraction[..., 0] - 0.85) / 0.05)
        * ramp((fraction[..., 1] - 0.85) / 0.05)
        * ramp((0.05 - mismatch) / 0.025)
    )


@jax.jit
def elliptical_shear_areas(outer: Array, inner: Array | None, nu: Array) -> Array:
    """Compute Cowper effective shear areas for solid or hollow ellipses.

    Args:
        outer: Outer semiaxes along material y/z, shape (..., 2), in metres.
        inner: Positive, strictly nested cavity semiaxes in the same order, or None for
            solids. Leading dimensions broadcast with outer.
        nu: Elastic Poisson ratio, broadcastable over the section batch.

    Returns:
        Effective shear areas in square metres, with the broadcast batch shape followed
        by size two. Callers validate finite positive properties outside traced
        execution.
    """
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
    weight = _ellipse_fast_weight(o, i)[:, None]

    def small(mask=False):
        """Evaluate the small-space branch.

        Args:
            mask: Replace inactive entries by safe inputs before evaluating a mixed batch.

        Returns:
            Section properties evaluated in the small harmonic trial space.
        """
        a, b, v = o, i, n
        if mask:
            active = weight[:, 0] > 0
            a = jnp.where(active[:, None], o, jnp.array([1.5, 1.0], dtype=o.dtype))
            b = jnp.where(active[:, None], i, jnp.array([1.49, 0.99], dtype=i.dtype))
            v = jnp.where(active, n, 0.3)
        return jax.vmap(
            lambda x, y, z: _hollow_ellipse_shear_areas(x, y, z, fast=True)
        )(a, b, v)

    def general():
        """Evaluate the general section branch.

        Returns:
            Section properties using the general approximation and smooth transitions.
        """
        w = jax.vmap(ellipse_surrogate.weight)(o, i)[:, None]

        def table():
            """Evaluate the polynomial approximation.

            Returns:
                Properties from the fixed polynomial approximation.
            """
            factors, _ = jax.vmap(ellipse_surrogate.values)(o, i, n)
            area = jnp.pi * (jnp.prod(o, axis=1) - jnp.prod(i, axis=1))
            return factors * area[:, None]

        def solve():
            """Evaluate and blend the harmonic branch.

            Returns:
                Properties from the reduced harmonic solve, blended near the polynomial domain boundary.
            """
            full = jax.vmap(_hollow_ellipse_shear_areas)(o, i, n)
            return jax.lax.cond(
                jnp.all(w == 0),
                lambda: full,
                lambda: 1 / (w / table() + (1 - w) / full),
            )

        reduced = jax.lax.cond(jnp.all(w == 1), table, solve)
        return jax.lax.cond(
            jnp.all(weight == 0),
            lambda: reduced,
            lambda: 1 / (weight / small(mask=True) + (1 - weight) / reduced),
        )

    return jax.lax.cond(jnp.all(weight == 1), small, general).reshape(*shape, 2)


@jax.jit
def elliptical_torsion(outer: Array, inner: Array | None) -> Array:
    """Compute the Saint-Venant constant independently of rotational inertia.

    Args:
        outer: Outer semiaxes along material y/z, shape (..., 2), in metres.
        inner: Positive, strictly nested cavity semiaxes in the same order, or None for
            solids. Leading dimensions broadcast with outer.

    Returns:
        Torsion constants in metres to the fourth power with the broadcast section batch
        shape.
    """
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
    weight = _ellipse_fast_weight(o, i)

    def small(mask=False):
        """Evaluate the small-space branch.

        Args:
            mask: Replace inactive entries by safe inputs before evaluating a mixed batch.

        Returns:
            Section properties evaluated in the small harmonic trial space.
        """
        a, b = o, i
        if mask:
            active = weight > 0
            a = jnp.where(active[:, None], o, jnp.array([1.5, 1.0], dtype=o.dtype))
            b = jnp.where(active[:, None], i, jnp.array([1.49, 0.99], dtype=i.dtype))
        return jax.vmap(lambda x, y: _hollow_ellipse_torsion(x, y, fast=True))(a, b)

    def general():
        """Evaluate the general section branch.

        Returns:
            Section properties using the general approximation and smooth transitions.
        """
        w = jax.vmap(ellipse_surrogate.weight)(o, i)

        def table():
            """Evaluate the polynomial approximation.

            Returns:
                Properties from the fixed polynomial approximation.
            """
            _, torsion = jax.vmap(ellipse_surrogate.values)(o, i, jnp.zeros(len(o)))
            return torsion * jnp.prod(o, axis=1) ** 2

        def solve():
            """Evaluate and blend the harmonic branch.

            Returns:
                Properties from the reduced harmonic solve, blended near the polynomial domain boundary.
            """
            full = jax.vmap(_hollow_ellipse_torsion)(o, i)
            return jax.lax.cond(
                jnp.all(w == 0), lambda: full, lambda: w * table() + (1 - w) * full
            )

        reduced = jax.lax.cond(jnp.all(w == 1), table, solve)
        return jax.lax.cond(
            jnp.all(weight == 0),
            lambda: reduced,
            lambda: weight * small(mask=True) + (1 - weight) * reduced,
        )

    return jax.lax.cond(jnp.all(weight == 1), small, general).reshape(shape)
