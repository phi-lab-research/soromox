"""Check custom declarations and validation."""

from dataclasses import replace

import pytest

import soromox.model as smx
from tests.cases.mechanisms import (
    compliant_arm,
    hinged_rod,
)


def test_shared_state_and_channel_order() -> None:
    """Bind three inputs and four state values to two ordered outputs."""
    arm = compliant_arm()
    shoulder, elbow = arm.joints
    slider = smx.JointSpec.prismatic("slide", axis=(1.0, 0.0, 0.0))
    arm = arm.attach(hinged_rod().root, parent=arm.links[1].tip, joint=slider)
    commands = ["V", "V", "1"]
    actuator_model = smx.CustomActuatorModel(
        name="coupled",
        version="1.0",
        parameters=(smx.FieldSpec("gain", "1", (2.0,)),),
        command_units=commands,
        effort_units=("Nm", "N"),
        state=(
            smx.FieldSpec("current", "A", [0.0, 0.0]),
            smx.FieldSpec("temperature", "K", (293.0, 293.0)),
        ),
        measurements=("rate", "coordinate"),
        sample_period=0.01,
        output_timing="afterUpdate",
    )
    with pytest.raises(ValueError, match="name"):
        replace(actuator_model, name="")
    with pytest.raises(ValueError, match="unique"):
        replace(actuator_model, parameters=actuator_model.parameters * 2)
    commands.reverse()
    targets = [
        smx.CoordinateTransmission.affine(
            coordinates=[elbow.coordinate(), shoulder.coordinate()],
            coefficients=[1, -2],
        ),
        smx.CoordinateTransmission(slider.coordinate(), gear=-2),
    ]
    drive = smx.ActuatorSpec(
        "drive",
        transmission=targets,
        model=actuator_model,
        command_ranges=[(-12, 12), (-12, 12), (0, 1)],
        effort_ranges=((-3, 3), (-5, 5)),
    )
    targets.reverse()
    assert drive.transmissions[0].coordinates == (
        elbow.coordinate(),
        shoulder.coordinate(),
    )
    assert drive.command_units == ("V", "V", "1")
    assert drive.effort_units == ("Nm", "N")
    assert (drive.num_control_inputs, drive.num_actuator_states, drive.num_efforts) == (
        3,
        4,
        2,
    )
    filtered = replace(drive, command_filter=smx.FirstOrderFilter(0.01))
    assert filtered.num_actuator_states == 7
    assert filtered.model is actuator_model
    assert (
        arm.with_actuators(filtered)
        .build(spatial_discretization=smx.GVS.rigid())
        .num_actuator_states
        == 7
    )
    motor = smx.ActuatorSpec(
        "motor",
        transmission=smx.CoordinateTransmission(shoulder.coordinate()),
        model=smx.DirectEffort(),
    )
    spec = arm.with_actuators(drive, motor)
    model = spec.build(spatial_discretization=smx.GVS.rigid())
    assert model.spec.actuators == (drive, motor)
    assert (model.num_control_inputs, model.num_actuator_states, model.num_efforts) == (
        4,
        4,
        3,
    )
    with pytest.raises(ValueError, match="Effort units"):
        replace(drive, transmission=targets)
    with pytest.raises(ValueError, match="one transmission"):
        replace(drive, model=smx.DirectEffort())
    with pytest.raises(ValueError, match="command_ranges"):
        replace(drive, command_ranges=((-1, 1),))
    with pytest.raises(ValueError, match="effort_ranges"):
        replace(drive, effort_ranges=((0, 1),))
    with pytest.raises(ValueError, match="output timing"):
        replace(actuator_model, sample_period=None)
    with pytest.raises(ValueError, match="output timing"):
        replace(actuator_model, output_timing=None)
    with pytest.raises(ValueError, match="unique"):
        replace(actuator_model, state=actuator_model.state * 2)
    with pytest.raises(ValueError, match="command_units"):
        replace(actuator_model, command_units=("",))
    with pytest.raises(ValueError, match="measurements"):
        replace(actuator_model, measurements=("unknown",))
