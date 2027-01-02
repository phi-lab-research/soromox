"""Sectional assumptions for isotropic rods."""

from dataclasses import dataclass
from math import isclose
from typing import Literal

from ._validation import _as_vector, _positive_scalar
from .cross_sections import CrossSection, CrossSectionProfile


@dataclass(frozen=True, slots=True, kw_only=True)
class RodConstitutiveLaw:
    """Choose the shear areas and torsion constant of an isotropic rod.

    Args:
        transverse_shear: Use effective areas or the full area of a solid.
        torsion: Use Saint-Venant torsion or the polar moment of a solid.
        shear_correction: Optional positive area factors along local y and z.
        torsion_constant: Optional positive torsion constant [m⁴].

    Raises:
        ValueError: If a choice is unknown or conflicts with an override.
    """

    transverse_shear: Literal["effective_area", "uniform"] = "effective_area"
    """Rule for the transverse shear areas."""
    torsion: Literal["saint_venant", "polar_moment"] = "saint_venant"
    """Rule for the torsional stiffness."""
    shear_correction: tuple[float, float] | None = None
    """Calibrated dimensionless area fractions in principal axes."""
    torsion_constant: float | None = None
    """Calibrated torsion constant [m⁴]."""

    def __post_init__(self) -> None:
        """Validate independent geometric rules and calibrated data."""
        if self.transverse_shear not in ("effective_area", "uniform"):
            raise ValueError("Unknown transverse shear law")
        if self.torsion not in ("saint_venant", "polar_moment"):
            raise ValueError("Unknown torsion law")
        if self.shear_correction is not None:
            factors = _as_vector(self.shear_correction, 2, "shear_correction")
            if min(factors) <= 0 or self.transverse_shear == "uniform":
                raise ValueError("Positive shear factors require effective_area")
            object.__setattr__(self, "shear_correction", factors)
        if self.torsion_constant is not None:
            if self.torsion == "polar_moment":
                raise ValueError("Choose either polar_moment or a torsion constant")
            object.__setattr__(
                self,
                "torsion_constant",
                _positive_scalar(self.torsion_constant, "torsion_constant"),
            )

    def validate(self, cross_section: CrossSection | CrossSectionProfile) -> None:
        """Check the domain at all knots of a section profile.

        Args:
            cross_section: Geometry before rotation into the link frame.

        Returns:
            None on successful validation.

        Raises:
            ValueError: If the chosen rules do not apply to this geometry.
        """
        sections = (
            cross_section.cross_sections
            if isinstance(cross_section, CrossSectionProfile)
            else (cross_section,)
        )
        for section in sections:
            inner = section.inner_dimensions
            if inner is None:
                continue
            if self.transverse_shear == "uniform" or self.torsion == "polar_moment":
                raise ValueError(
                    "Uniform shear and polar torsion require solid cross sections"
                )
            if section.shape == "rectangular" and self.torsion_constant is None:
                h, w = section.dimensions
                if not isclose(h - inner[0], w - inner[1], rel_tol=1e-6):
                    raise ValueError(
                        "Marshall torsion requires uniform walls or an explicit torsion_constant"
                    )
            if section.shape == "elliptical" and (
                self.shear_correction is None or self.torsion_constant is None
            ):
                h, w = section.dimensions
                if max(h / w, w / h) > 5 or any(
                    not 0.01 <= a / b <= 0.99
                    for a, b in zip(inner, section.dimensions, strict=True)
                ):
                    raise ValueError(
                        "Outside the hollow ellipse table, supply shear_correction and torsion_constant"
                    )
