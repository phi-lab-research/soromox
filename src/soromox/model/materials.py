"""Elastic material properties and longitudinal interpolation."""

from dataclasses import KW_ONLY, dataclass

import numpy as np

from ._validation import _as_vector, _finite, _Matrix, _matrix, _positive_scalar


@dataclass(frozen=True, slots=True)
class IsotropicMaterial:
    """Specify two independent elastic constants.

    Args:
        young_modulus: Positive Young's modulus [Pa].
        poisson_ratio: Poisson ratio in (-1, 0.5].
        shear_modulus: Positive shear modulus [Pa] in place of Poisson ratio.
        viscosity: Nonnegative dynamic viscosity [Pa·s].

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
    viscosity: float = 0.0
    """Dynamic viscosity in Pa·s."""

    def __post_init__(self) -> None:
        """Check the selected pair while preserving the independent inputs."""
        object.__setattr__(
            self, "viscosity", _finite(self.viscosity, "viscosity", minimum=0)
        )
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
        """Identify the independent inputs.

        Returns:
            Elastic constants and viscosity in parameter storage order.
        """
        return (
            "young_modulus",
            "poisson_ratio" if self.shear_modulus is None else "shear_modulus",
            "viscosity",
        )


@dataclass(frozen=True, slots=True)
class SectionalLinearMaterial:
    """Prescribe stiffness and damping in the material frame.

    Args:
        stiffness: Symmetric positive semidefinite 6 × 6 operator mapping
            curvature and translational strain to moment and force in SI units.
        damping: Corresponding rate operator. Omit for zero damping.

    Raises:
        ValueError: If either matrix has invalid dimensions, symmetry or passivity.
    """

    stiffness: _Matrix
    """Angular then linear stiffness, including coupling."""
    damping: _Matrix | None = None
    """Angular then linear damping in the same axes."""

    def __post_init__(self) -> None:
        """Freeze the two validated operators in angular then linear order."""
        object.__setattr__(self, "stiffness", _matrix(self.stiffness, 6, "stiffness"))
        damping = np.zeros((6, 6)) if self.damping is None else self.damping
        object.__setattr__(self, "damping", _matrix(damping, 6, "damping"))

    @property
    def parameter_names(self) -> tuple[str, ...]:
        """Identify the independent operators.

        Returns:
            The stiffness and damping field names.
        """
        return ("stiffness", "damping")


@dataclass(frozen=True, slots=True)
class MaterialProfile:
    """Interpolate independent material properties linearly along a link.

    Args:
        knots: Strictly increasing link fractions including zero and one.
        materials: Elastic constants at each corresponding knot.

    Raises:
        ValueError: If the knots do not partition the full link.
        TypeError: If the material family is unsupported.
    """

    knots: tuple[float, ...]
    """Normalized material positions."""
    materials: tuple[IsotropicMaterial | SectionalLinearMaterial, ...]
    """Elastic and viscous constants or pairs of sectional matrices."""

    def __post_init__(self) -> None:
        """Check the interval and freeze the knot values.

        Returns:
            None. Store immutable positions and material samples.

        Raises:
            ValueError: If the knot count, order or endpoints are invalid.
            TypeError: If a sample is not a supported material.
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
        if not all(
            isinstance(x, (IsotropicMaterial, SectionalLinearMaterial))
            for x in materials
        ):
            raise TypeError("Expected rod material at each knot")
        if any(x.parameter_names != materials[0].parameter_names for x in materials):
            raise ValueError(
                "Use the same independent material parameters at every knot"
            )
        object.__setattr__(self, "materials", materials)
        object.__setattr__(self, "knots", knots)

    @property
    def parameter_names(self) -> tuple[str, ...]:
        """Identify inputs to interpolate along the link.

        Returns:
            Parameter names shared by all profile knots.
        """
        return self.materials[0].parameter_names
