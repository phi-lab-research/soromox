__all__ = [
    "GVSLinkStructure",
    "GVSJointStructure",
    "GVSStrainBasisStructure",
    "GVSSegmentStructure",
    "GVSStructure",
]

from typing import Any

import equinox as eqx

from soromox.systems.components import (
    CrossSectionGeometry,
    ProfileType,
    RodConstitutiveLaw,
)
from soromox.systems.components.cross_sections import validate_section_profiles


class GVSLinkStructure(eqx.Module):
    """Static link choices for one GVS segment.

    This stores only choices that affect compilation or dispatch. Numeric link
    values such as length, material constants, and cross-section dimensions live
    in ``GVSParams.link``.

    Attributes:
        cross_section_geometry: Static cross-section boundary family.
        cross_section_profile_types: Profile type for each geometry dimension.
        cross_section_profile_parameter_counts: Number of packed coefficients
            consumed by each geometry dimension.
        hollow: Whether an additional wall-thickness profile defines a cavity.
        constitutive_law: Static transverse-shear and torsion choices.
    """

    cross_section_geometry: CrossSectionGeometry = eqx.field(static=True)
    cross_section_profile_types: tuple[ProfileType, ...] = eqx.field(static=True)
    cross_section_profile_parameter_counts: tuple[int, ...] = eqx.field(static=True)
    hollow: bool = eqx.field(static=True, default=False)
    constitutive_law: RodConstitutiveLaw = eqx.field(
        static=True, default=RodConstitutiveLaw()
    )

    def __check_init__(self) -> None:
        if not isinstance(self.constitutive_law, RodConstitutiveLaw):
            raise TypeError("constitutive_law must be a RodConstitutiveLaw.")
        self.constitutive_law.validate_geometry(
            self.cross_section_geometry, self.hollow
        )
        validate_section_profiles(
            self.cross_section_geometry,
            self.cross_section_profile_types,
            self.cross_section_profile_parameter_counts,
            hollow=self.hollow,
        )


class GVSJointStructure(eqx.Module):
    """Static joint choices for one GVS segment.

    Joint stiffness and damping are dynamic and live in ``GVSParams.joint``.

    Attributes:
        type: Joint family name.
        axis: Material-frame axis for axis-based joints.
        plane: Motion plane for planar joints.
        pitch: Translation per radian for a helical joint.
    """

    type: str = eqx.field(static=True)
    axis: str = eqx.field(static=True, default="x")
    plane: str = eqx.field(static=True, default="xy")
    pitch: float = eqx.field(static=True, default=0.0)


class GVSStrainBasisStructure(eqx.Module):
    """Derived static linear-basis layout for one GVS segment.

    Reference strain is dynamic and lives in ``GVSParams.segments[i].link.reference_strain``.

    Attributes:
        type: Variable-strain basis family.
        strain_selector: Six-element active-strain mask.
        basis_order: Six-element basis-order tuple.
    """

    type: str = eqx.field(static=True)
    strain_selector: tuple[Any, ...] = eqx.field(static=True)
    basis_order: tuple[Any, ...] = eqx.field(static=True)


class GVSSegmentStructure(eqx.Module):
    """Static structure for one GVS segment.

    Attributes:
        link: Static link geometry and profile choices.
        joint: Static joint kinematic choices.
        basis: Derived linear-basis choices, or ``None`` for a general field.
        num_gauss_points: Number of Gauss points used for segment quadrature.
        num_link_coordinates: Active link coordinate count for a general field.
        parameterization_layout: PyTree structure and array signatures used to
            validate numeric updates without storing duplicate parameter values.
    """

    link: GVSLinkStructure = eqx.field(static=True)
    joint: GVSJointStructure = eqx.field(static=True)
    basis: GVSStrainBasisStructure | None = eqx.field(static=True)
    num_gauss_points: int = eqx.field(static=True)
    num_link_coordinates: int | None = eqx.field(static=True, default=None)
    parameterization_layout: Any = eqx.field(static=True, default=None)

    @property
    def link_dof(self) -> int:
        """Active coordinate width, independent of a linear basis representation.

        Returns:
            Number of active strain coordinates for this segment.
        """
        if self.basis is None:
            if self.num_link_coordinates is None or self.num_link_coordinates < 0:
                raise ValueError(
                    "General parameterizations require num_link_coordinates >= 0."
                )
            return self.num_link_coordinates
        multiplier = 2 if self.basis.type == "fourier" else 1
        return sum(
            int(active) * (multiplier * int(order) + 1)
            for active, order in zip(
                self.basis.strain_selector, self.basis.basis_order, strict=True
            )
        )


class GVSStructure(eqx.Module):
    """Static GVS segment structure and padded layout choices.

    ``segments`` stores stripped static segment structures: joint families, basis
    families/orders/active masks, quadrature counts, and cross-section families.
    Dynamic numeric values live in ``GVSParams``.

    Attributes:
        segments: Non-empty tuple of static segment structures.
        max_dof: Common padded link and joint generalized-coordinate dimension,
            or ``None`` before construction resolves it.
        max_num_gauss_points: Common quadrature padding size, or ``None`` before
            construction resolves it.
        scale_rotational_basis_by_length: Whether rotational strain-basis rows
            are divided by link length.
    """

    segments: tuple[GVSSegmentStructure, ...] = eqx.field(static=True)
    max_dof: int | None = eqx.field(static=True, default=None)
    max_num_gauss_points: int | None = eqx.field(static=True, default=None)
    scale_rotational_basis_by_length: bool = eqx.field(static=True, default=False)
