"""Elastic material properties and longitudinal interpolation."""

from dataclasses import KW_ONLY, dataclass

from ._validation import _as_vector, _positive_scalar


@dataclass(frozen=True, slots=True)
class IsotropicMaterial:
    """Specify two independent elastic constants.

    Args:
        young_modulus: Positive Young's modulus [Pa].
        poisson_ratio: Poisson ratio in (-1, 0.5].
        shear_modulus: Positive shear modulus [Pa] in place of Poisson ratio.

    Raises:
        ValueError: If the constants are missing, redundant or nonphysical.
    """

    young_modulus: float
    """Young's modulus [Pa]."""
    poisson_ratio: float | None = None
    """Supplied Poisson ratio, if independent."""
    _: KW_ONLY
    shear_modulus: float | None = None
    """Supplied shear modulus [Pa], if independent."""

    def __post_init__(self) -> None:
        """Check the selected pair while preserving the independent inputs."""
        young = _positive_scalar(self.young_modulus, "young_modulus")
        object.__setattr__(self, "young_modulus", young)
        if (self.poisson_ratio is None) == (self.shear_modulus is None):
            raise ValueError("Specify exactly one of poisson_ratio and shear_modulus")
        if self.shear_modulus is not None:
            shear = _positive_scalar(self.shear_modulus, "shear_modulus")
            object.__setattr__(self, "shear_modulus", shear)
            ratio = young / (2 * shear) - 1
        else:
            ratio = float(self.poisson_ratio)
            object.__setattr__(self, "poisson_ratio", ratio)
        if not -1 < ratio <= 0.5:
            raise ValueError("Poisson ratio must be in (-1, 0.5]")

    @property
    def parameter_names(self) -> tuple[str, ...]:
        """Return the independent fields interpolated before resolving E, G and ν."""
        return (
            "young_modulus",
            "poisson_ratio" if self.shear_modulus is None else "shear_modulus",
        )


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
        if any(x.parameter_names != materials[0].parameter_names for x in materials):
            raise ValueError(
                "Use the same independent material parameters at every knot"
            )
        object.__setattr__(self, "materials", materials)
        object.__setattr__(self, "knots", knots)

    @property
    def parameter_names(self) -> tuple[str, ...]:
        """Return the common independent fields of the material samples."""
        return self.materials[0].parameter_names
