"""Check cross section dimensions, material axes and longitudinal profiles."""

from math import pi

import numpy as np
import pytest

import soromox.model as smx


def test_cavities_and_orientation() -> None:
    """Use radii, full rectangle extents and semiaxes in material order."""
    circle = smx.CrossSection.circular(radius=0.01, wall_thickness=0.002)
    rectangle = smx.CrossSection.rectangular(
        height=0.02, width=0.01, wall_thickness=0.002, angle=pi / 2
    )
    ellipse = smx.CrossSection.elliptical(
        semi_major=0.01, semi_minor=0.005, inner_semiaxes=(0.008, 0.003)
    )
    assert circle.inner_dimensions == (0.008,)
    assert rectangle.dimensions == (0.02, 0.01)
    assert rectangle.inner_dimensions == (0.016, 0.006)
    assert rectangle.angle == pi / 2
    assert ellipse == smx.CrossSection.elliptical(
        semi_major=0.01, semi_minor=0.005, wall_thickness=0.002
    )


def test_taper_splits_quadrature_on_rigid_and_deformable_rods() -> None:
    """Split at each cross section corner without adding strain coordinates."""
    knots = [0.0, 0.2, 0.5, 1.0]
    cross_sections = tuple(
        smx.CrossSection.circular(radius=r) for r in (0.01, 0.012, 0.011, 0.008)
    )
    profile = smx.CrossSectionProfile(knots=knots, cross_sections=cross_sections)
    assert profile.cross_sections == cross_sections
    knots.clear()
    link = smx.LinkSpec(
        "rod",
        length=0.2,
        density=1050,
        cross_section=profile,
        material=smx.IsotropicMaterial(2e6, 0.45),
    )
    spec = smx.ModelSpec(link)
    for choice, width in (
        (smx.GVS.rigid(), 0),
        (smx.GVS.legendre(order=0, cells=2), 12),
    ):
        model = spec.build(spatial_discretization=choice)
        grid = model.link_layouts[0].quadrature
        assert (
            model.num_generalized_coordinates
            == model.num_generalized_velocities
            == width
        )
        assert grid.boundaries == (0, 0.2, 0.5, 1)
        assert len(grid.weights) == 15
        assert grid.cell_indices[-1] == choice.cells - 1
    with pytest.raises(ValueError, match="nodes per cell"):
        spec.build(spatial_discretization=smx.GVS.legendre(order=5))


def test_reject_invalid_cross_sections_and_profiles() -> None:
    """Reject impossible cavities and incompatible interpolation endpoints."""
    for wall in (0, -0.1, 0.5, np.nan):
        with pytest.raises(ValueError):
            smx.CrossSection.rectangular(height=1, width=2, wall_thickness=wall)
    with pytest.raises(ValueError, match="either"):
        smx.CrossSection.elliptical(
            semi_major=2, semi_minor=1, inner_semiaxes=(1, 0.5), wall_thickness=0.1
        )
    with pytest.raises(ValueError, match="angle"):
        smx.CrossSection.rectangular(height=1, width=2, angle=np.inf)
    circle = smx.CrossSection.circular(radius=1)
    for end in (
        smx.CrossSection.circular(radius=1, wall_thickness=0.2),
        smx.CrossSection.rectangular(height=1, width=2),
    ):
        with pytest.raises(ValueError, match="family"):
            smx.CrossSectionProfile((0, 1), (circle, end))
    for knots in ((0, 0.5), (0.2, 1), (0, 0, 1), (0, 0.8, 0.2, 1), (0, np.nan, 1)):
        with pytest.raises(ValueError, match="knots"):
            smx.CrossSectionProfile(knots, (circle,) * len(knots))


def test_constitutive_inputs() -> None:
    """Validate independent constants and the domain of section formulas."""
    for values in (
        {},
        {"poisson_ratio": 0.3, "shear_modulus": 1.0},
        {"shear_modulus": 0.3},
    ):
        with pytest.raises(ValueError):
            smx.IsotropicMaterial(1.0, **values)
    with pytest.raises(ValueError, match="same independent"):
        smx.MaterialProfile(
            (0, 1),
            (smx.IsotropicMaterial(2, 0.3), smx.IsotropicMaterial(2, shear_modulus=1)),
        )
    tube = smx.CrossSection.circular(radius=1, wall_thickness=0.2)
    for law in (
        smx.RodConstitutiveLaw(transverse_shear="uniform"),
        smx.RodConstitutiveLaw(torsion="polar_moment"),
    ):
        with pytest.raises(ValueError, match="solid"):
            law.validate(tube)
    with pytest.raises(ValueError):
        smx.RodConstitutiveLaw(shear_correction=(0.5, 0))
    with pytest.raises(ValueError):
        smx.RodConstitutiveLaw(torsion_constant=-0.01)
    box = smx.CrossSection("rectangular", (3, 2), inner_dimensions=(2, 0.5))
    with pytest.raises(ValueError, match="uniform walls"):
        smx.RodConstitutiveLaw().validate(box)
    smx.RodConstitutiveLaw(torsion_constant=0.2).validate(box)


def test_material_passivity() -> None:
    """Require positive dissipation and prevent applying corrections twice."""
    for invalid in (
        np.full((6, 6), np.nan),
        np.eye(5),
        -np.eye(6),
        np.triu(np.ones((6, 6))),
    ):
        with pytest.raises(ValueError):
            smx.SectionalLinearMaterial(invalid)
    with pytest.raises(ValueError):
        smx.IsotropicMaterial(1e6, 0.3, viscosity=-1)
    k = np.ones((6, 6))
    material = smx.SectionalLinearMaterial(k)
    k[:] = 0.0
    assert np.all(np.asarray(material.stiffness) == 1)
    assert not np.any(material.damping)
    with pytest.raises(ValueError, match="already include"):
        smx.LinkSpec(
            "rod",
            length=0.2,
            density=900,
            cross_section=smx.CrossSection.circular(radius=0.01),
            material=material,
            constitutive_law=smx.RodConstitutiveLaw(),
        )
