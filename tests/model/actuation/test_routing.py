"""Validate directed route geometry and attachment ownership."""

from dataclasses import replace

import numpy as np
import pytest

import soromox.model as smx
from tests.cases.mechanisms import hinged_rod

Path = smx.routing.PrescribedPath


def test_default_chord_and_five_flexor_variants() -> None:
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
    channel = smx.routing.Lumen(
        links=[link], cross_sections=[smx.CrossSection.circular(radius=0.004)]
    )
    constrained = smx.routing.ShortestPath(constraint=channel)
    spans = [
        smx.Span(start, end, routing=r)
        for r in (linear, inset, coil, chord.routing, constrained)
    ]
    assert len(set(spans)) == 5
    assert spans[-1].routing.constraint.links == (link,)
    assert smx.ThreadlikeTransmission(chord).route.elements == (chord,)


def test_span_world_counts() -> None:
    """Broadcast one shared endpoint and reject incompatible world axes."""
    rod = hinged_rod().root
    entrance = rod.frame(s=(0.01, 0.02))
    for routing in (smx.routing.ShortestPath(), Path.linear(intercept_yz=(0, 0))):
        smx.Span(entrance, rod.frame(s=(0.1,)), routing=routing)
        with pytest.raises(ValueError, match="world counts"):
            smx.Span(entrance, rod.frame(s=(0.1, 0.12, 0.14)), routing=routing)


def test_reverse_profiles_and_broadcast_entrance() -> None:
    """Measure profile distance from the entrance in both directions."""
    link = hinged_rod().root
    a = link.frame(s=(0.0, 0.01), offset_yz=(0.002, 0.0))
    b = link.frame(s=(0.1, 0.11), offset_yz=(0.003, 0.0))
    ramp = Path.linear(intercept_yz=(0.002, 0.0), slope_yz=(0.01, 0.0))
    smx.Span(a, b, routing=ramp)
    smx.Span(
        b, a, routing=Path.linear(intercept_yz=(0.003, 0.0), slope_yz=(-0.01, 0.0))
    )
    smx.Span(
        b,
        a,
        routing=Path.piecewise_linear(
            knots=[0, 1], offsets_yz=[(0.003, 0), (0.002, 0)]
        ),
    )
    with pytest.raises(ValueError, match="endpoints"):
        smx.Span(b, a, routing=ramp)
    with pytest.raises(ValueError, match="endpoints"):
        smx.Span(link.frame(s=0, offset_yz=(0.002, 0)), b, routing=ramp)
    half = link.frame(s=0.025, offset_yz=(0, 0.003))
    origin = link.frame(s=0, offset_yz=(0.003, 0))
    smx.Span(origin, half, routing=Path.helical(radius=0.003, pitch=0.10))
    smx.Span(
        half, origin, routing=Path.helical(radius=0.003, pitch=-0.10, phase=np.pi / 2)
    )


def test_custom_profile_and_attenuation_contract() -> None:
    """Require second derivatives for distributed turning losses."""
    link = hinged_rod().root
    profile = smx.routing.CustomProfile(
        implementation=smx.ImplementationSpec(
            name="wave", version="1", backends=("warp",)
        ),
        start_yz=(0, 0),
        end_yz=(0, 0),
        breakpoints=(0.25,),
    )
    span = smx.Span(link.base, link.tip, routing=Path(profile=profile))
    loss = smx.Attenuation(0.3)
    with pytest.raises(ValueError, match="second"):
        replace(span, friction=loss)
    sliding = replace(
        span, routing=Path(profile=replace(profile, derivative_order=2)), friction=loss
    )
    assert smx.ThreadlikeTransmission(sliding, tension_ref="last").route.has_friction
    with pytest.raises(ValueError, match="pulling end"):
        smx.ThreadlikeTransmission(sliding, tension_ref="mean")


def test_reject_malformed_profiles_and_missing_attachments() -> None:
    """Reject missing anchors, sample axes and bad profile geometry."""
    a, b = hinged_rod().links
    for bad in (None, a.frame(s=[[0.01]])):
        with pytest.raises(ValueError):
            smx.Span(bad, a.tip)
    for pitch in (0, np.nan, np.inf):
        with pytest.raises(ValueError, match="pitch"):
            Path.helical(radius=0.01, pitch=pitch)
    for knots in (
        (0.0, 0.0, 1.0),
        (0.0, 1.0),
        (0.0, 0.8, 0.7),
        (0.1, 0.5, 1.0),
        (0.0, np.nan, 1.0),
    ):
        with pytest.raises(ValueError, match="knots"):
            Path.piecewise_linear(knots=knots, offsets_yz=[(0, 0)] * 3)
    linear = Path.linear(intercept_yz=(0, 0))
    with pytest.raises(ValueError, match="one rod"):
        smx.Span(a.base, b.tip, routing=linear)
    with pytest.raises(ValueError, match="nonzero"):
        smx.Span(a.base, a.frame(s=0.0), routing=linear)
    with pytest.raises(ValueError, match="transverse"):
        smx.Span(a.base.offset(smx.Transform((0.01, 0, 0))), a.tip, routing=linear)
    with pytest.raises(ValueError, match="chord"):
        smx.Span(a.base, a.tip, friction=smx.Attenuation(0.2))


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
        "drive", transmission=smx.ThreadlikeTransmission(span), law=smx.DirectEffort()
    )
    with pytest.raises(ValueError, match="crossing"):
        spec.with_actuators(drive)
    with pytest.raises(ValueError, match="Constraint links"):
        smx.ModelSpec(a, actuators=(drive,))
    smx.ModelSpec(a).attach(b, parent=a.tip).with_actuators(drive)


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
    motor = smx.ActuatorSpec(
        "winch", transmission=smx.JointEffort(shaft, gear=5.0), law=smx.DirectEffort()
    )
    cable = smx.ElasticTendon(
        smx.ThreadlikeTransmission(route), rest_length=0.62, stiffness=500.0
    )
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
    drive = smx.ActuatorSpec(
        "pull",
        transmission=smx.ThreadlikeTransmission(branches),
        law=smx.DirectEffort(),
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
    """Keep an implementation declaration and reject unconnected regions."""
    spec = hinged_rod()
    a, b = spec.links
    implementation = smx.ImplementationSpec(
        name="offset_channel",
        version="1",
        backends=("warp",),
        parameters=(smx.FieldSpec("offset", "m", (0.001, 0.002)),),
    )
    constraint = smx.routing.CustomConstraint(
        links=(a, b), implementation=implementation
    )
    path = smx.routing.ShortestPath(constraint=constraint)
    span = smx.Span(a.base, b.tip, routing=path)
    assert span.routing.constraint.implementation is implementation
    with pytest.raises(ValueError, match="constraint link"):
        smx.Span(b.base, a.tip, routing=path)
    drive = smx.ActuatorSpec(
        "drive", transmission=smx.ThreadlikeTransmission(span), law=smx.DirectEffort()
    )
    with pytest.raises(ValueError, match="crossing"):
        spec.with_actuators(drive)
    with pytest.raises(TypeError, match="implementation"):
        replace(constraint, implementation=None)
    with pytest.raises(TypeError, match="CustomConstraint"):
        smx.routing.ShortestPath(constraint="unknown")
