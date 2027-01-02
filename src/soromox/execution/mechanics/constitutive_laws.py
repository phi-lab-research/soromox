"""Sectional compliance data shared by both mechanics backends."""

from functools import cache
from importlib.resources import files
from typing import TypeVar

import numpy as np

from ...model import CrossSection, RodConstitutiveLaw
from ...utils._spline import uniform_cubic_basis

Scalar = TypeVar("Scalar")


def rectangular_shear_area(
    depth: Scalar, breadth: Scalar, inner_depth: Scalar, inner_breadth: Scalar
) -> Scalar:
    """Integrate the Jourawski shear energy of a solid or hollow rectangle.

    Args:
        depth: Dimension along the shear force [m].
        breadth: Perpendicular dimension [m].
        inner_depth: Cavity depth, or zero [m].
        inner_breadth: Cavity breadth, or zero [m].

    Returns:
        Effective area [m²]. The two polynomial integrals cover the central
        webs and the outer flanges, including their reflections.
    """
    a, b = inner_depth / depth, inner_breadth / breadth
    strip, web = 1 - a, 1 - b
    x, y = strip * (1 + a), web * a**2
    central = a / web * (x**2 + 4 / 3 * x * y + 8 / 15 * y**2)
    outer = strip**3 * (4 / 3 - strip + strip**2 / 5)
    return depth * breadth * (4 / 9) * (1 - b * a**3) ** 2 / (central + outer)


def ellipse_shear_factor(a: Scalar, b: Scalar, nu: Scalar) -> Scalar:
    """Evaluate Cowper's shear correction for a solid ellipse.

    Args:
        a: Semiaxis along the shear force [m].
        b: Perpendicular semiaxis [m].
        nu: Poisson ratio.

    Returns:
        Dimensionless effective area fraction.
    """
    r = (b / a) ** 2
    return 12 * (1 + nu) * (3 + r) / (40 + 37 * nu + (16 + 10 * nu) * r + nu * r**2)


@cache
def _ellipse_table() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load the hollow ellipse surrogate.

    Returns:
        Section spline coefficients, span starts and cubic weights.
    """
    path = files("soromox").joinpath("systems", "components", "_ellipse_surrogate.npz")
    with path.open("rb") as stream, np.load(stream) as data:
        coefficients = data["coefficients"]
    return coefficients, *uniform_cubic_basis(len(coefficients))


def _ellipse_compliance(
    outer: np.ndarray, inner: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    """Resolve the validated hollow ellipse spline once per material site.

    Args:
        outer: Outer semiaxes [m].
        inner: Cavity semiaxes [m].

    Returns:
        Intercept and slope of (1 + ν) / k in both directions and J [m⁴].
        The elastic inputs remain independent device parameters.
    """
    coefficients, starts, basis = _ellipse_table()
    aspect = np.log(outer[0] / outer[1])
    odds = np.log(inner / (outer - inner))
    mean = odds.mean()
    z = np.array([[aspect, *odds], [0, mean, mean], [aspect, mean, mean]]) / [
        np.log(5.2),
        np.log(199),
        np.log(199),
    ]
    x = (z + 1) * ((len(coefficients) - 1) / 2)
    cell = np.clip(x.astype(int), 0, len(coefficients) - 2)
    weights = np.einsum(
        "ijk,ijkl->ijl", (x - cell)[..., None] ** np.arange(4), basis[cell]
    )
    i, j, k = (starts[cell][..., None] + np.arange(4)).transpose(1, 0, 2)
    local = coefficients[i[:, :, None, None], j[:, None, :, None], k[:, None, None, :]]
    logs, circle, homothetic = np.einsum(
        "bi,bj,bk,bijkp->bp", *weights.transpose(1, 0, 2), local
    )
    ratio = (1 / (1 + np.exp(-mean))) ** 2
    term = (1 + ratio) ** 2
    low = 6 * term / (7 * term + 20 * ratio)
    high = 9 * term / (10 * term + 26 * ratio)
    factors = np.exp(logs[:4] - circle[:4]) * [low, low, high, high]
    intercept = 1 / factors[:2]
    slope = 2 * (1.5 / factors[2:] - intercept)
    torsion = (
        np.prod(outer) ** 2
        * np.pi
        / (2 * np.cosh(aspect))
        * (1 - ratio**2)
        * np.exp(logs[4] - homothetic[4])
    )
    return intercept, slope, torsion


def section_metadata(
    law: RodConstitutiveLaw | None,
    sections: tuple[CrossSection, ...],
    knots: tuple[float, ...],
    fraction: float,
    inner: list[float],
) -> tuple[float, ...]:
    """Encode independent shear and torsion rules at one quadrature point.

    Args:
        law: Geometric corrections, absent for prescribed matrices.
        sections: Cross sections in knot order.
        knots: Normalized profile positions.
        fraction: Position along the link.
        inner: Interpolated cavity dimensions [m].

    Returns:
        Shear factors, torsion override (negative for polar), spline axes
        and the two pairs of compliance coefficients. Zero selects geometry.
    """
    if law is None:
        return (0.0,) * 9
    shear = law.shear_correction or (
        (1.0, 1.0) if law.transverse_shear == "uniform" else (0.0, 0.0)
    )
    torsion = law.torsion_constant or (-1.0 if law.torsion == "polar_moment" else 0.0)
    if sections[0].shape == "elliptical" and inner[0] and (not shear[0] or not torsion):
        outer = np.array(
            [
                np.interp(fraction, knots, values)
                for values in zip(*(s.dimensions for s in sections), strict=True)
            ]
        )
        intercept, slope, twist = _ellipse_compliance(outer, np.asarray(inner))
        return (*shear, torsion or twist, *outer, *intercept, *slope)
    return (*shear, torsion, *([0.0] * 6))
