"""Check threadlike declarations and validation."""

from dataclasses import replace

import pytest

import soromox.model as smx
from tests.cases.mechanisms import (
    filtered_flexor,
    hinged_rod,
)


def test_one_route_for_tension_compression_and_pressure() -> None:
    """Share geometry while keeping coordinate signs, units and actuator models distinct."""
    spec = filtered_flexor()
    tensile = spec.actuators[0].transmissions[0]
    route = tensile.route
    push = smx.Pushrod(route)
    chamber = smx.Chamber(route, area=2e-5)
    assert push.route is chamber.route is route
    assert tensile.coordinate_scale == -1 and push.coordinate_scale == 1
    assert tensile.effort_unit == push.effort_unit == "N"
    assert chamber.effort_unit == "Pa"
    direct = smx.ActuatorSpec("pusher", transmission=push, model=smx.DirectEffort())
    assert direct.num_control_inputs == direct.num_efforts == 1
    assert direct.num_actuator_states == 0
    with pytest.raises(ValueError, match="nonnegative"):
        replace(direct, command_ranges=((-1, 2),))
    filtered = replace(direct, command_filter=spec.actuators[0].command_filter)
    assert filtered.num_actuator_states == 1
    with pytest.raises(TypeError, match="tensile"):
        smx.ElasticTendon(push, rest_length=0.1, stiffness=3)
    with pytest.raises(TypeError, match="tension_ref"):
        smx.Pushrod(route, tension_ref="first")
    with pytest.raises(TypeError, match="tension_ref"):
        smx.Chamber(route, area=2e-5, tension_ref="first")
    with pytest.raises(ValueError, match="area"):
        replace(chamber, area=0.0)
    assert all(
        isinstance(device, smx.ThreadlikeTransmission)
        for device in (tensile, push, chamber)
    )
    assert chamber.coordinate_scale * 100_000 == pytest.approx(2.0)
    assert smx.Pushrod(route.elements[0]).route.elements == route.elements
    assert smx.Chamber(route.elements[0], area=2e-5).route.elements == route.elements
    rough = replace(route.elements[0], friction=smx.Attenuation(0.2))
    with pytest.raises(ValueError, match="lossless"):
        smx.Pushrod(rough)
    with pytest.raises(ValueError, match="lossless"):
        smx.Chamber(rough, area=2e-5)
    with pytest.raises(ValueError, match="outside"):
        hinged_rod().with_actuators(replace(direct, transmission=chamber))
