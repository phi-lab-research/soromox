"""Check constraints declarations and validation."""

from dataclasses import replace

import numpy as np
import pytest

import soromox.model as smx
from tests.cases.mechanisms import hinged_rod


def test_lumen_fits_the_narrowest_cross_section() -> None:
    """Check the lumen at an interior profile knot as well as both ends."""
    end = smx.CrossSection.circular(radius=0.008)
    waist = smx.CrossSection.circular(radius=0.004)
    profile = smx.CrossSectionProfile(
        knots=(0.0, 0.5, 1.0), cross_sections=(end, waist, end)
    )
    rod = smx.LinkSpec(
        "taper",
        length=0.2,
        density=1050.0,
        cross_section=profile,
        material=smx.IsotropicMaterial(young_modulus=2e6, poisson_ratio=0.45),
    )
    smx.routing.Lumen(links=(rod,), cross_sections=(waist,))
    with pytest.raises(ValueError, match="exceeds cross section"):
        smx.routing.Lumen(links=(rod,), cross_sections=(end,))


def test_lumen_membership_and_explicit_joint_crossing() -> None:
    """Keep a constrained span inside the authored channel across welds."""
    spec = hinged_rod()
    a, b = spec.links
    for links, radii in (
        ([], []),
        ([a, a], [0.001, 0.001]),
        ([a], []),
        ([a], [0.005]),
        ([a], [-1]),
    ):
        with pytest.raises(ValueError):
            smx.routing.Lumen(
                links=links,
                cross_sections=tuple(
                    smx.CrossSection.circular(radius=r) for r in radii
                ),
            )
    circle = smx.CrossSection.circular(radius=0.002)
    lumen = smx.routing.Lumen(links=[a, b], cross_sections=[circle, circle])
    path = smx.routing.ShortestPath(constraint=lumen)
    with pytest.raises(ValueError, match="inside"):
        smx.Span(a.frame(s=0, offset_yz=(0.003, 0)), b.tip, routing=path)
    span = smx.Span(a.base, b.tip, routing=path)
    drive = smx.ActuatorSpec(
        "drive", transmission=smx.Tendon(span), model=smx.DirectEffort()
    )
    with pytest.raises(ValueError, match="crossing"):
        spec.with_actuators(drive)
    with pytest.raises(ValueError, match="Constraint links"):
        smx.ModelSpec(a, actuators=(drive,))
    smx.ModelSpec(a).attach(b, parent=a.tip).with_actuators(drive)


def test_channel_shape_and_rotated_endpoint_checks() -> None:
    """Check rectangular corners, elliptical boundaries and rotated local offsets."""
    rod, circular = hinged_rod().links
    box = smx.CrossSection.rectangular(height=0.010, width=0.004)
    ellipse = smx.CrossSection.elliptical(semi_major=0.005, semi_minor=0.002)
    point = rod.frame(s=0.0, offset_yz=(0.004, 0.0018))
    rectangular = smx.routing.Lumen(links=(rod,), cross_sections=(box,))
    oval = smx.routing.Lumen(links=(rod,), cross_sections=(ellipse,))
    smx.Span(point, rod.tip, routing=smx.routing.ShortestPath(constraint=rectangular))
    with pytest.raises(ValueError, match="inside"):
        smx.Span(point, rod.tip, routing=smx.routing.ShortestPath(constraint=oval))
    for shape in (box, ellipse):
        with pytest.raises(ValueError, match="exceeds"):
            smx.routing.Lumen(
                links=(rod,), cross_sections=(replace(shape, angle=np.pi / 2),)
            )
    # The corners of a 12 mm square protrude beyond an 8 mm radius circle.
    square = smx.CrossSection.rectangular(height=0.012, width=0.012)
    with pytest.raises(ValueError, match="exceeds"):
        smx.routing.Lumen(links=(circular,), cross_sections=(square,))
    with pytest.raises(ValueError, match="solid"):
        smx.routing.Lumen(
            links=(rod,),
            cross_sections=(
                smx.CrossSection.circular(radius=0.002, wall_thickness=0.001),
            ),
        )


def test_channel_follows_twisting_cavity_in_every_world() -> None:
    """Interpolate the cavity angle at both material endpoints of each world."""
    section = smx.CrossSection.elliptical(
        semi_major=0.010, semi_minor=0.006, inner_semiaxes=(0.006, 0.003)
    )
    profile = smx.CrossSectionProfile(
        knots=(0, 1), cross_sections=(section, replace(section, angle=np.pi / 2))
    )
    rod = smx.LinkSpec(
        "twist",
        length=0.2,
        density=1000,
        cross_section=profile,
        material=smx.IsotropicMaterial(2e6, 0.45),
    )
    channel = smx.CrossSection.elliptical(semi_major=0.005, semi_minor=0.002)
    lumen = smx.routing.Lumen(links=(rod,), cross_sections=(channel,))
    with pytest.raises(ValueError, match="exceeds"):
        replace(lumen, cross_sections=(replace(channel, angle=np.pi / 2),))
    routing = smx.routing.ShortestPath(constraint=lumen)
    end = rod.frame(fraction=1, offset_yz=(0.0, 0.004))
    smx.Span(rod.frame(s=0, offset_yz=(0.004, 0)), end, routing=routing)
    with pytest.raises(ValueError, match="inside"):
        smx.Span(rod.frame(s=(0, 0.1), offset_yz=(0.004, 0)), end, routing=routing)


def test_custom_constraint_retains_geometry_and_checks_link_ownership() -> None:
    """Keep region parameters and reject unconnected regions."""
    spec = hinged_rod()
    a, b = spec.links
    constraint = smx.routing.CustomConstraint(
        links=(a, b),
        name="offset_channel",
        version="1",
        parameters=(smx.FieldSpec("offset", "m", (0.001, 0.002)),),
    )
    path = smx.routing.ShortestPath(constraint=constraint)
    span = smx.Span(a.base, b.tip, routing=path)
    assert span.routing.constraint is constraint
    assert constraint.parameters[0].values == (0.001, 0.002)
    with pytest.raises(ValueError, match="constraint link"):
        smx.Span(b.base, a.tip, routing=path)
    drive = smx.ActuatorSpec(
        "drive", transmission=smx.Tendon(span), model=smx.DirectEffort()
    )
    with pytest.raises(ValueError, match="crossing"):
        spec.with_actuators(drive)
    with pytest.raises(ValueError, match="version"):
        replace(constraint, version=" ")
    with pytest.raises(TypeError, match="CustomConstraint"):
        smx.routing.ShortestPath(constraint="unknown")
