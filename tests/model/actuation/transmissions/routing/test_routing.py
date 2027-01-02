"""Check routing declarations and validation."""

from dataclasses import replace
from math import pi

import pytest

import soromox.model as smx
from tests.cases.mechanisms import hinged_rod

Path = smx.routing.PrescribedPath


def test_default_chord_and_four_flexor_variants() -> None:
    """Keep each physical choice distinct even for identical endpoints."""
    link = hinged_rod().root
    start = link.frame(s=0.0, offset_yz=(0.003, 0.0))
    end = link.frame(fraction=1.0, offset_yz=(0.003, 0.0))
    linear = Path.linear(intercept_yz=(0.003, 0.0))
    assert linear.profile.slope_yz == (0.0, 0.0)
    inset = Path.piecewise_linear(
        knots=(0, 0.5, 1), offsets_yz=((0.003, 0), (0.002, 0), (0.003, 0))
    )
    coil = Path.helical(radius=0.003, pitch=0.05)
    chord = smx.Span(start, end)
    assert chord.routing == smx.routing.ShortestPath()
    spans = [
        smx.Span(start, end, routing=r) for r in (linear, inset, coil, chord.routing)
    ]
    assert len(set(spans)) == 4
    assert smx.Tendon(chord).route.elements == (chord,)


def test_span_world_counts() -> None:
    """Broadcast one shared endpoint and reject incompatible world axes."""
    rod = hinged_rod().root
    entrance = rod.frame(s=(0.01, 0.02))
    for routing in (smx.routing.ShortestPath(), Path.linear(intercept_yz=(0, 0))):
        smx.Span(entrance, rod.frame(s=(0.1,)), routing=routing)
        with pytest.raises(ValueError, match="world counts"):
            smx.Span(entrance, rod.frame(s=(0.1, 0.12, 0.14)), routing=routing)


def test_winch_guide_and_optional_bend_friction() -> None:
    """Declare the winch from the plan with either a lossless or frictional idler."""
    rod = hinged_rod().root
    rotor = smx.LinkSpec(
        "rotor", mass=0.02, inertia_com=smx.diagonal_inertia(6e-7, 6e-7, 1e-6)
    )
    shaft = smx.JointSpec.revolute("shaft", axis=(0, 0, 1))
    spec = smx.ModelSpec(rod).attach(rotor, parent=rod.tip, joint=shaft)
    drum = smx.Cylinder(shaft.child_anchor, 0.01)
    anchor = shaft.child_anchor.offset(smx.Transform((0.01, 0, 0)))
    spool = smx.Spool(hinge=shaft, cylinder=drum, anchor=anchor, turns=3)
    idler = smx.Cylinder(smx.world_frame.offset(smx.Transform((0.05, 0.08, 0))), 0.008)
    side = smx.world_frame.offset(smx.Transform((0.05, 0.1, 0)))
    wrap = smx.CylinderWrap(cylinder=idler, side=side)
    lead = smx.world_frame.offset(smx.Transform((-0.02, 0.003, 0)))
    inlet = rod.frame(s=0, offset_yz=(0.003, 0))
    tip = rod.frame(fraction=1, offset_yz=(0.003, 0))
    internal = smx.Span(inlet, tip, routing=Path.linear(intercept_yz=(0.003, 0)))
    other = (smx.Guide(lead), smx.Span(lead, inlet), internal)
    route = smx.Route([spool, wrap, *other])
    assert not route.has_friction
    with pytest.raises(ValueError, match="lossless"):
        smx.Pushrod(route)
    with pytest.raises(ValueError, match="lossless"):
        smx.Chamber(route, area=2e-5)
    motor = smx.ActuatorSpec(
        "winch",
        transmission=smx.FixedRatioTransmission(shaft.coordinate(), gear=5.0),
        model=smx.DirectEffort(),
    )
    cable = smx.ElasticTendon(smx.Tendon(route), rest_length=0.62, stiffness=500.0)
    loaded = spec.with_actuators(motor).with_passive_elements(cable)
    assert loaded.build(spatial_discretization=smx.GVS.rigid()).num_control_inputs == 1
    bend = replace(wrap, friction=smx.Capstan(mu_static=0.25, mu_kinetic=0.2))
    rough = smx.Route((spool, bend, *other))
    assert rough.has_friction
    with pytest.raises(ValueError, match="lossless"):
        smx.Branch(rough, divisor=2)
    with pytest.raises(ValueError, match="static"):
        smx.Capstan(0.1, 0.2)
    with pytest.raises(ValueError, match="off axis"):
        replace(spool, anchor=shaft.child_anchor)
    with pytest.raises(ValueError, match="rotating"):
        replace(spool, anchor=shaft.parent_anchor)
    with pytest.raises(ValueError, match="axes"):
        replace(spool, cylinder=smx.Cylinder(anchor, 0.01))
    with pytest.raises(ValueError, match="start"):
        smx.Route((smx.Guide(lead), spool, internal))
    with pytest.raises(ValueError, match="endpoints"):
        smx.Route((wrap, internal))


def test_branch_divisors_and_foreign_frames() -> None:
    """Check each lossless branch and reject disconnected spans."""
    a, b = hinged_rod().links
    first = smx.Route([smx.Span(a.base, a.tip)])
    second = smx.Route([smx.Guide(a.tip), smx.Guide(b.tip)])
    with pytest.raises(ValueError, match="divisor"):
        smx.Branch(first, divisor=0)
    branches = smx.BranchedRoute([smx.Branch(first), smx.Branch(second, divisor=2)])
    with pytest.raises(ValueError, match="lossless"):
        smx.Pushrod(branches)
    with pytest.raises(ValueError, match="lossless"):
        smx.Chamber(branches, area=2e-5)
    drive = smx.ActuatorSpec(
        "pull",
        transmission=smx.Tendon(branches),
        model=smx.DirectEffort(),
    )
    with pytest.raises(ValueError, match="outside"):
        smx.ModelSpec(a, actuators=[drive])
    smx.ModelSpec(a).attach(b, parent=a.tip).with_actuators(drive)
    with pytest.raises(ValueError, match="crossing"):
        smx.Route([*first.elements, smx.Span(b.base, b.tip)])
    with pytest.raises(ValueError, match="Disconnected"):
        smx.Route([smx.Guide(a.tip), smx.Span(b.base, b.tip)])
    with pytest.raises(ValueError, match="two endpoints"):
        smx.Route([smx.Guide(a.tip)])


def test_channel_geometry() -> None:
    """Check rotated channels at a boundary, in both directions and worlds."""
    rod = hinged_rod().root
    section = smx.CrossSection.rectangular(height=0.002, width=0.004)
    channel = smx.routing.Channel(section, offset_yz=(0.003, 0))
    assert channel.residual((0.004, 0.002)) == pytest.approx(0.0)
    path = smx.routing.ShortestPath(constraint=channel)
    a = rod.frame(fraction=(0.0, 0.7), offset_yz=(0.003, 0))
    b = rod.frame(fraction=(1.0, 0.2), offset_yz=(0.004, 0.002))
    assert smx.Span(a, b, routing=path).end == b
    with pytest.raises(ValueError, match="outside the channel"):
        smx.Span(a, rod.tip, routing=path)
    with pytest.raises(ValueError, match="distinct"):
        smx.Span(a, rod.frame(fraction=(0.1, 0.7)), routing=path)
    other = hinged_rod().root
    with pytest.raises(ValueError, match="one rod"):
        smx.Span(a, other.tip, routing=path)
    smx.Route((smx.Span(a, b, routing=path), smx.Span(b, other.base)))


def test_twisted_channel_and_profile_neck() -> None:
    """Check principal axes and an interior violation between feasible ends."""

    def section(radius: float, angle: float) -> smx.CrossSection:
        """Make a rotated host ellipse.

        Args:
            radius: Horizontal semiaxis.
            angle: Orientation in the material plane.

        Returns:
            Solid elliptical geometry.
        """
        return smx.CrossSection.elliptical(
            semi_major=radius, semi_minor=0.01, angle=angle
        )

    channel = smx.routing.Channel(smx.CrossSection.circular(radius=0.001), (0.003, 0))
    path = smx.routing.ShortestPath(constraint=channel)
    for radius in (0.004, 0.0035):
        profile = smx.CrossSectionProfile(
            (0, 0.5, 1), (section(0.01, 0), section(radius, 0), section(0.01, pi / 2))
        )
        rod = smx.LinkSpec(
            "link",
            length=0.1,
            density=1000,
            material=smx.IsotropicMaterial(1e6, 0.3),
            cross_section=profile,
        )
        a = rod.frame(s=0, offset_yz=(0.003, 0))
        b = rod.frame(fraction=1, offset_yz=(0, 0.003))
        if radius == 0.004:
            smx.Span(a, b, routing=path)
        else:
            with pytest.raises(ValueError, match="outside the rod"):
                smx.Span(a, b, routing=path)
