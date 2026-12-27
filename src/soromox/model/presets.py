"""Model factories with explicit SI inputs and no numerical dependencies."""

from collections.abc import Sequence

from .cross_sections import (
    CrossSection,
    CrossSectionProfile,
    IsotropicMaterial,
    MaterialProfile,
)
from .graph import ModelSpec
from .specs import JointSpec, LinkSpec, diagonal_inertia


def pendulum(*, lengths: Sequence[float], masses: Sequence[float]) -> ModelSpec:
    """Build a chain of uniform slender rods with vertical gravity.

    Args:
        lengths: Rod lengths in meters.
        masses: Rod masses in kilograms, in the same order.

    Returns:
        Planar pendulum with angles measured from the positive x axis.

    Raises:
        ValueError: For empty, mismatched or nonpositive inputs.
    """
    if not len(lengths) or len(lengths) != len(masses):
        raise ValueError("Supply a mass for every pendulum link")
    for index, (length, mass) in enumerate(zip(lengths, masses, strict=True)):
        if length <= 0 or mass <= 0:
            raise ValueError("Pendulum lengths and masses must be positive")
        moment = mass * length**2 / 12
        link = LinkSpec(
            f"rod_{index}",
            mass=mass,
            com=(length / 2, 0, 0),
            inertia_com=diagonal_inertia(0, moment, moment),
            tip=(length, 0, 0),
        )
        joint = JointSpec.revolute(f"pivot_{index}", axis=(0, 0, 1))
        if index == 0:
            spec = ModelSpec(link, root_joint=joint, gravity=(0, -9.81, 0))
        else:
            spec = spec.attach(link, parent=spec.links[-1].tip, joint=joint)
    return spec


def planar_hsa(
    *,
    length: float,
    density: float,
    cross_section: CrossSection,
    material: IsotropicMaterial,
    curvature: float = 0.0,
    stretch: float = 1.0,
) -> ModelSpec:
    """Describe an equivalent planar handed shearing auxetic backbone.

    Args:
        length: Reference length in meters.
        density: Effective density in kg/m³.
        cross_section: Equivalent section of the paired rods.
        material: Effective material at the selected motor setting.
        curvature: Rest curvature in rad/m at that setting.
        stretch: Rest axial stretch ratio.

    Returns:
        Fixed planar backbone for a prescribed operating point.
    """
    return ModelSpec(
        LinkSpec(
            "planar_hsa",
            length=length,
            density=density,
            cross_section=cross_section,
            material=material,
            strain_plane="xy",
            reference_strain=(0, 0, curvature, stretch, 0, 0),
        ),
        gravity=(0, -9.81, 0),
    )


def helicoidal(
    *,
    length: float,
    density: float,
    cross_section: CrossSection | CrossSectionProfile,
    material: IsotropicMaterial | MaterialProfile,
    twist: float,
) -> ModelSpec:
    """Describe an equivalent helicoidal rod with a prescribed rest twist.

    Args:
        length: Reference length in meters.
        density: Effective density in kg/m³.
        cross_section: Effective cross section or taper along the backbone.
        material: Homogenized isotropic properties along the backbone.
        twist: Signed rest twist in rad/m.

    Returns:
        Fixed spatial backbone using the supplied effective properties.
    """
    return ModelSpec(
        LinkSpec(
            "helicoidal",
            length=length,
            density=density,
            cross_section=cross_section,
            material=material,
            reference_strain=(twist, 0, 0, 1, 0, 0),
        )
    )
