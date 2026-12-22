"""Check prescribed declarations and validation."""

from dataclasses import replace

import numpy as np
import pytest

import soromox.model as smx
from tests.cases.mechanisms import hinged_rod

Path = smx.routing.PrescribedPath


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
        name="wave",
        version="1",
        start_yz=(0, 0),
        end_yz=(0, 0),
        breakpoints=(0.25,),
    )
    span = smx.Span(link.base, link.tip, routing=Path(profile=profile))
    with pytest.raises(ValueError, match="version"):
        replace(profile, version="")
    loss = smx.Attenuation(0.3)
    with pytest.raises(ValueError, match="second"):
        replace(span, friction=loss)
    sliding = replace(
        span, routing=Path(profile=replace(profile, derivative_order=2)), friction=loss
    )
    assert smx.Tendon(sliding, tension_ref="last").route.has_friction
    with pytest.raises(ValueError, match="pulling end"):
        smx.Tendon(sliding, tension_ref="mean")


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
