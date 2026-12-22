"""Check actuators declarations and validation."""

from dataclasses import replace

import numpy as np
import pytest

import soromox.model as smx
from tests.cases.mechanisms import (
    Flexor,
    filtered_flexor,
    hinged_rod,
)


def test_filtered_flexor_and_pressure_chamber() -> None:
    """Give each filter one continuous state in its conjugate effort unit."""
    spec = filtered_flexor()
    (drive,) = spec.actuators
    model = spec.build(spatial_discretization=smx.GVS.legendre(order=0))
    assert model.num_generalized_coordinates == model.num_generalized_velocities == 6
    assert (
        model.num_control_inputs == model.num_efforts == model.num_actuator_states == 1
    )
    assert drive.model.time_constant == Flexor().time_constant
    assert drive.command_units == drive.effort_units == ("N",)
    chamber = smx.Chamber(drive.transmission.route, area=2e-5)
    pressure = smx.ActuatorSpec(
        "pressure",
        transmission=chamber,
        model=smx.FilteredPressure(0.01, initial_effort=500),
    )
    assert pressure.command_units == pressure.effort_units == ("Pa",)
    assert pressure.num_actuator_states == 1
    assert spec.with_actuators(pressure).actuators == (pressure,)
    assert spec.with_actuators().actuators == ()
    assert spec.actuators == (drive,)
    with pytest.raises(ValueError, match="tensile"):
        replace(drive, transmission=chamber)
    with pytest.raises(ValueError, match="chamber"):
        replace(pressure, transmission=drive.transmission)
    for cls in (smx.FilteredPressure, smx.FilteredTension):
        with pytest.raises(ValueError, match="time_constant"):
            cls(0.0)
        with pytest.raises(ValueError, match="initial_effort"):
            cls(0.1, initial_effort=-1.0)
    for invalid in (((1, 0),), ((0, np.inf),), ((0, 1), (2, 3)), ((-1, 2),)):
        with pytest.raises(ValueError):
            replace(drive, command_ranges=invalid)
        with pytest.raises(ValueError):
            replace(drive, effort_ranges=invalid)


def test_reject_repeated_loads_and_foreign_attachments() -> None:
    """Prevent reusing a tension boundary or projecting a drive twice."""
    rod = filtered_flexor()
    (drive,) = rod.actuators
    cable = smx.ElasticTendon(drive.transmission, rest_length=0.19, stiffness=500.0)
    with pytest.raises(ValueError, match="only once"):
        rod.with_actuators(drive, drive)
    with pytest.raises(ValueError, match="duplicate"):
        rod.with_actuators(drive, replace(drive, name="second"))
    with pytest.raises(ValueError, match="duplicate"):
        rod.with_passive_elements(cable)
    with pytest.raises(ValueError, match="outside"):
        hinged_rod().with_passive_elements(cable)
    with pytest.raises(TypeError, match="passive_elements"):
        rod.with_passive_elements(drive)
    with pytest.raises(ValueError, match="damping"):
        replace(cable, damping=-1.0)
