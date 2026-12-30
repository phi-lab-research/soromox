"""Validate continuous command filters independently of the actuator model."""

from dataclasses import replace

import pytest

import soromox.model as smx
from tests.cases.mechanisms import filtered_flexor, hinged_rod


def test_filter_settings_and_composition() -> None:
    """Check finite settings and keep the filter separate from the model."""
    for value in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="time_constant"):
            smx.FirstOrderFilter(value)
    for value in (float("inf"), float("nan")):
        with pytest.raises(ValueError, match="initial_value"):
            smx.FirstOrderFilter(0.1, initial_value=value)
    drive = filtered_flexor().actuators[0]
    with pytest.raises(TypeError, match="command_filter"):
        replace(drive, command_filter=smx.DirectEffort())
    with pytest.raises(TypeError, match="actuator model"):
        replace(drive, model=drive.command_filter)
    assert replace(drive, command_filter=None).num_actuator_states == 0


def test_signed_joint_command() -> None:
    """Allow negative initial torque on a bidirectional joint."""
    spec = hinged_rod()
    motor = smx.ActuatorSpec(
        "motor",
        transmission=smx.CoordinateTransmission(spec.joints[1].coordinate()),
        model=smx.DirectEffort(),
        command_filter=smx.FirstOrderFilter(0.02, initial_value=-0.25),
    )
    assert motor.command_units == ("Nm",)
    assert motor.num_actuator_states == 1
    assert motor.command_filter.initial_value == -0.25


def test_signed_input_to_tensile_drive() -> None:
    """Allow signed input voltage even when the model outputs tension."""
    drive = filtered_flexor().actuators[0]
    motor = smx.CustomActuatorModel(
        name="winch", version="1", command_units=("V",), effort_units=("N",)
    )
    winch = replace(
        drive,
        model=motor,
        command_filter=smx.FirstOrderFilter(0.05, initial_value=-1.0),
        command_ranges=((-12.0, 12.0),),
    )
    assert winch.command_units == ("V",)
    assert winch.effort_units == ("N",)
    assert winch.num_actuator_states == 1
