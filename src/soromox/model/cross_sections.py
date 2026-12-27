"""Cross sections, longitudinal profiles and constitutive data for rod links."""

from __future__ import annotations

from dataclasses import KW_ONLY, dataclass
from math import isfinite
from typing import Literal

from ._validation import _as_vector, _positive_scalar


@dataclass(frozen=True, slots=True)
class CrossSection:
    """Specify cross section geometry in the material yz plane at one location.

    Args:
        shape: Cross section family.
        dimensions: Radius, full rectangle extents or ellipse semiaxes [m].
            Pairs are ordered along local y and z before rotation.
        inner_dimensions: Concentric cavity in the same convention. Omit
            for a solid cross section.
        angle: Unwrapped rotation of the cross section about material x [rad].

    Raises:
        ValueError: If dimensions are invalid, a cavity reaches the outer
            boundary or the angle is nonfinite.
    """

    shape: Literal["circular", "rectangular", "elliptical"]
    """Cross section family determining the interpretation of dimensions."""
    dimensions: tuple[float, ...]
    """Outer dimensions in factory argument order [m]."""
    _: KW_ONLY
    inner_dimensions: tuple[float, ...] | None = None
    """Cavity dimensions [m] or None for a solid cross section."""
    angle: float = 0.0
    """Orientation relative to the material axes [rad]."""

    def __post_init__(self) -> None:
        """Validate and freeze the cross section geometry."""
        sizes = {"circular": 1, "rectangular": 2, "elliptical": 2}
        if self.shape not in sizes:
            raise ValueError("Unknown cross section shape")
        size = sizes[self.shape]
        dims = _as_vector(self.dimensions, size, "cross section dimensions")
        if min(dims) <= 0:
            raise ValueError("Cross section dimensions must be positive")
        object.__setattr__(self, "dimensions", dims)
        if self.inner_dimensions is not None:
            inner = _as_vector(self.inner_dimensions, size, "inner dimensions")
            if any(not 0 < a < b for a, b in zip(inner, dims, strict=True)):
                raise ValueError(
                    "Cavity dimensions must be positive and strictly inside the cross section"
                )
            object.__setattr__(self, "inner_dimensions", inner)
        angle = float(self.angle)
        if not isfinite(angle):
            raise ValueError("Cross section angle must be finite")
        object.__setattr__(self, "angle", angle)

    @classmethod
    def circular(
        cls, *, radius: float, wall_thickness: float | None = None
    ) -> CrossSection:
        """Create a solid circle or circular tube.

        Args:
            radius: Outer radius [m].
            wall_thickness: Radial wall thickness [m]. Omit for a solid circle.

        Returns:
            A circular cross section storing the outer and optional inner radius.

        Raises:
            ValueError: If the radius or wall is invalid.
        """
        inner = None if wall_thickness is None else (radius - wall_thickness,)
        return cls("circular", (radius,), inner_dimensions=inner)

    @classmethod
    def rectangular(
        cls,
        *,
        height: float,
        width: float,
        wall_thickness: float | None = None,
        angle: float = 0.0,
    ) -> CrossSection:
        """Create a solid rectangle or rectangular tube.

        Args:
            height: Full outer extent along local y [m].
            width: Full outer extent along local z [m].
            wall_thickness: Thickness on each side [m]. Omit for a solid cross section.
            angle: Rotation about material x [rad].

        Returns:
            A cross section storing height followed by width.

        Raises:
            ValueError: If the dimensions, wall or angle are invalid.
        """
        inner = None
        if wall_thickness is not None:
            inner = (height - 2 * wall_thickness, width - 2 * wall_thickness)
        return cls("rectangular", (height, width), inner_dimensions=inner, angle=angle)

    @classmethod
    def elliptical(
        cls,
        *,
        semi_major: float,
        semi_minor: float,
        inner_semiaxes: tuple[float, float] | None = None,
        wall_thickness: float | None = None,
        angle: float = 0.0,
    ) -> CrossSection:
        """Create an ellipse with an optional concentric cavity.

        Args:
            semi_major: Outer semiaxis along local y [m].
            semi_minor: Outer semiaxis along local z [m].
            inner_semiaxes: Cavity semiaxes along local y and z [m].
            wall_thickness: Offset subtracted from both outer semiaxes [m].
                This gives a generally varying thickness along the normal.
            angle: Rotation about material x [rad].

        Returns:
            An ellipse in the supplied axis order.

        Raises:
            ValueError: If both cavity options are present or geometry is invalid.
        """
        if wall_thickness is not None:
            if inner_semiaxes is not None:
                raise ValueError("Choose either inner_semiaxes or wall_thickness")
            inner_semiaxes = (semi_major - wall_thickness, semi_minor - wall_thickness)
        return cls(
            "elliptical",
            (semi_major, semi_minor),
            inner_dimensions=inner_semiaxes,
            angle=angle,
        )


@dataclass(frozen=True, slots=True)
class CrossSectionProfile:
    """Describe piecewise linear changes in cross section dimensions and angle.

    Args:
        knots: Strictly increasing fractions of reference length from 0 to 1.
        cross_sections: One cross section per knot, all of the same family and cavity type.

    Raises:
        TypeError: If an entry is not a cross section.
        ValueError: If knots are invalid or cross sections have incompatible geometry.
    """

    knots: tuple[float, ...]
    """Normalized positions including the link entrance and exit."""
    cross_sections: tuple[CrossSection, ...]
    """Cross section values at successive knots."""

    def __post_init__(self) -> None:
        """Ensure each interval interpolates a consistent geometry."""
        cross_sections = tuple(self.cross_sections)
        knots = _as_vector(self.knots, len(cross_sections), "cross section knots")
        if (
            len(knots) < 2
            or knots[0] != 0
            or knots[-1] != 1
            or any(
                left >= right for left, right in zip(knots[:-1], knots[1:], strict=True)
            )
        ):
            raise ValueError("Cross section knots must strictly increase from 0 to 1")
        if not all(
            isinstance(cross_section, CrossSection) for cross_section in cross_sections
        ):
            raise TypeError("Expected a CrossSection at each knot")
        first = cross_sections[0]
        for cross_section in cross_sections[1:]:
            if cross_section.shape != first.shape or (
                cross_section.inner_dimensions is None
            ) != (first.inner_dimensions is None):
                raise ValueError(
                    "Cross section family and cavity type must match at all knots"
                )
        object.__setattr__(self, "knots", knots)
        object.__setattr__(self, "cross_sections", cross_sections)


@dataclass(frozen=True, slots=True)
class IsotropicMaterial:
    """Describe a homogeneous isotropic elastic material.

    Args:
        young_modulus: Positive Young's modulus [Pa].
        poisson_ratio: Ratio of transverse contraction to axial extension.

    Raises:
        ValueError: If the modulus is nonpositive or nonfinite, or the ratio is
            outside the open interval (-1, 0.5).
    """

    young_modulus: float
    """Young's modulus [Pa]."""
    poisson_ratio: float
    """Dimensionless Poisson ratio."""

    def __post_init__(self) -> None:
        """Normalize the elastic constants and check their ranges."""
        object.__setattr__(
            self, "young_modulus", _positive_scalar(self.young_modulus, "young_modulus")
        )
        ratio = float(self.poisson_ratio)
        if not -1 < ratio < 0.5:
            raise ValueError("Poisson ratio must be in (-1, 0.5)")
        object.__setattr__(self, "poisson_ratio", ratio)


@dataclass(frozen=True, slots=True)
class MaterialProfile:
    """Interpolate isotropic properties linearly in material coordinates.

    Args:
        knots: Strictly increasing link fractions including zero and one.
        materials: Elastic constants at each corresponding knot.

    Raises:
        ValueError: If the knots do not partition the full link.
        TypeError: If the material family is unsupported.
    """

    knots: tuple[float, ...]
    """Normalized material positions."""
    materials: tuple[IsotropicMaterial, ...]
    """Isotropic Young moduli and Poisson ratios."""

    def __post_init__(self) -> None:
        """Check the interval and freeze the knot values.

        Returns:
            None. Store immutable positions and material samples.

        Raises:
            ValueError: If the knot count, order or endpoints are invalid.
            TypeError: If a sample is not an isotropic material.
        """
        materials = tuple(self.materials)
        knots = _as_vector(self.knots, len(materials), "material knots")
        if (
            len(knots) < 2
            or knots[0] != 0
            or knots[-1] != 1
            or any(b <= a for a, b in zip(knots[:-1], knots[1:], strict=True))
        ):
            raise ValueError("Material knots must increase from 0 to 1")
        if not all(isinstance(x, IsotropicMaterial) for x in materials):
            raise TypeError("Expected isotropic material at each knot")
        object.__setattr__(self, "materials", materials)
        object.__setattr__(self, "knots", knots)
