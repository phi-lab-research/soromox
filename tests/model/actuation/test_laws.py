"""Check physical actuator, passive load and implementation declarations."""

from dataclasses import replace

import numpy as np
import pytest

import soromox.model as smx
from tests.cases.mechanisms import (
    Arm,
    Flexor,
    compliant_arm,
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
    assert drive.law.time_constant == Flexor().time_constant
    assert drive.command_units == drive.effort_units == ("N",)
    chamber = smx.Chamber(drive.transmission.route, area=2e-5)
    pressure = smx.ActuatorSpec(
        "pressure",
        transmission=chamber,
        law=smx.FilteredPressure(0.01, initial_effort=500),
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


def test_arm_motor_and_coupled_passive_matrix() -> None:
    """Keep the shoulder command separate from coupled passive torque."""
    upper, forearm = compliant_arm().links
    shoulder = smx.JointSpec.revolute("shoulder", axis=(0, 0, 1))
    elbow = smx.JointSpec.revolute("elbow", axis=(0, 1, 0))
    motor = smx.ActuatorSpec(
        "motor", transmission=smx.JointEffort(shoulder), law=smx.DirectEffort()
    )
    graph = smx.ModelSpec(root=upper, root_joint=shoulder, actuators=[motor]).attach(
        forearm, parent=upper.tip, joint=elbow
    )
    case = Arm()
    stiffness = np.diag(case.stiffness)
    stiffness[0, 1] = stiffness[1, 0] = -0.1
    springs = smx.JointImpedance(
        "springs",
        joints=[shoulder, elbow],
        rest=(0, 0),
        stiffness=stiffness,
        damping=np.diag(case.damping),
    )
    stiffness[:] = 0
    model = graph.with_passive_elements(springs).build()
    assert model.spec.passive_elements[0].stiffness == ((0.5, -0.1), (-0.1, 0.3))
    assert model.spec.with_passive_elements().passive_elements == ()
    assert (
        model.num_generalized_coordinates,
        model.num_generalized_velocities,
        model.num_control_inputs,
        model.num_actuator_states,
    ) == (2, 2, 1, 0)
    assert motor.command_units == ("Nm",)
    assert graph.passive_elements == ()
    with pytest.raises(ValueError, match="only once"):
        graph.with_passive_elements(springs, springs)
    with pytest.raises(ValueError, match="outside"):
        compliant_arm().with_passive_elements(springs)
    arm = compliant_arm()
    with pytest.raises(ValueError, match="Duplicate stiffness"):
        arm.with_passive_elements(replace(springs, joints=arm.joints))
    for invalid in ([[1, 2], [2, 1]], [[1, 0], [1, 1]], [[1]], [[np.nan, 0], [0, 1]]):
        with pytest.raises(ValueError, match="damping"):
            replace(springs, damping=invalid)
    with pytest.raises(ValueError, match="rest"):
        replace(springs, rest=[0.0])


def test_shared_state_and_channel_order() -> None:
    """Bind three inputs and four state values to two ordered outputs."""
    arm = compliant_arm()
    shoulder, elbow = arm.joints
    slider = smx.JointSpec.prismatic("slide", axis=(1.0, 0.0, 0.0))
    arm = arm.attach(hinged_rod().root, parent=arm.links[1].tip, joint=slider)
    implementation = smx.ImplementationSpec(
        name="coupled",
        version="1.0",
        backends=("jax", "warp"),
        derivatives=("analytic", "autodiff"),
        parameters=(smx.FieldSpec("gain", "1", (2.0,)),),
    )
    commands = ["V", "V", "1"]
    law = smx.CustomLaw(
        implementation=implementation,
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
    commands.reverse()
    targets = [
        smx.FixedTransmission(joints=[elbow, shoulder], coefficients=[1, -2]),
        smx.JointEffort(slider, gear=-2),
    ]
    drive = smx.ActuatorSpec(
        "drive",
        transmission=targets,
        law=law,
        command_ranges=[(-12, 12), (-12, 12), (0, 1)],
        effort_ranges=((-3, 3), (-5, 5)),
    )
    targets.reverse()
    assert drive.transmissions[0].joints == (elbow, shoulder)
    assert drive.command_units == ("V", "V", "1")
    assert drive.effort_units == ("Nm", "N")
    assert (drive.num_control_inputs, drive.num_actuator_states, drive.num_efforts) == (
        3,
        4,
        2,
    )
    motor = smx.ActuatorSpec(
        "motor", transmission=smx.JointEffort(shoulder), law=smx.DirectEffort()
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
        replace(drive, law=smx.DirectEffort())
    with pytest.raises(ValueError, match="command_ranges"):
        replace(drive, command_ranges=((-1, 1),))
    with pytest.raises(ValueError, match="effort_ranges"):
        replace(drive, effort_ranges=((0, 1),))
    with pytest.raises(ValueError, match="output timing"):
        replace(law, sample_period=None)
    with pytest.raises(ValueError, match="output timing"):
        replace(law, output_timing=None)
    with pytest.raises(ValueError, match="unique"):
        replace(law, state=law.state * 2)
    with pytest.raises(ValueError, match="command_units"):
        replace(law, command_units=("",))
    with pytest.raises(ValueError, match="measurements"):
        replace(law, measurements=("unknown",))
    with pytest.raises(ValueError, match="backends"):
        replace(implementation, backends=("auto",))
    with pytest.raises(ValueError, match="finite|Invalid"):
        smx.FieldSpec("gain", "1", (np.inf,))


def test_compound_motion_gear_and_mixed_units() -> None:
    """Select scalar motions within a compound and require explicit conversions."""
    hinge = smx.JointSpec.revolute("hinge", axis=(0, 0, 1))
    slide = smx.JointSpec.prismatic("slide", axis=(1, 0, 0))
    wrist = smx.JointSpec.compound("wrist", motions=(hinge, slide))
    with pytest.raises(ValueError, match="coordinate_unit"):
        smx.FixedTransmission(joints=(hinge, slide), coefficients=(0.2, 1))
    mapping = smx.FixedTransmission(
        joints=(hinge, slide), coefficients=(0.2, 1), coordinate_unit="m"
    )
    assert mapping.effort_unit == "N"
    drive = smx.ActuatorSpec("cable", transmission=mapping, law=smx.DirectEffort())
    spec = smx.ModelSpec(compliant_arm().root, root_joint=wrist, actuators=(drive,))
    assert spec.build().num_control_inputs == 1
    with pytest.raises(ValueError, match="scalar"):
        smx.JointEffort(wrist)
    with pytest.raises(ValueError, match="Gear"):
        smx.JointEffort(hinge, gear=0.0)
    with pytest.raises(ValueError, match="nonzero"):
        replace(mapping, coefficients=(0, 0))
    with pytest.raises(ValueError, match="outside"):
        compliant_arm().with_actuators(drive)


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


def test_one_route_for_tension_compression_and_pressure() -> None:
    """Share geometry while keeping coordinate signs, units and laws distinct."""
    spec = filtered_flexor()
    tensile = spec.actuators[0].transmission
    route = tensile.route
    push = smx.ThreadlikeTransmission(route, mode="compression")
    chamber = smx.Chamber(route, area=2e-5)
    assert push.route is chamber.route is route
    assert tensile.coordinate_scale == -1 and push.coordinate_scale == 1
    assert tensile.effort_unit == push.effort_unit == "N"
    assert chamber.effort_unit == "Pa"
    direct = smx.ActuatorSpec("pusher", transmission=push, law=smx.DirectEffort())
    assert direct.num_control_inputs == direct.num_efforts == 1
    assert direct.num_actuator_states == 0
    with pytest.raises(ValueError, match="nonnegative"):
        replace(direct, command_ranges=((-1, 2),))
    with pytest.raises(ValueError, match="tensile"):
        replace(direct, law=smx.FilteredTension(0.1))
    with pytest.raises(TypeError, match="tensile"):
        smx.ElasticTendon(push, rest_length=0.1, stiffness=3)
    with pytest.raises(ValueError, match="tension reference"):
        replace(push, tension_ref="first")
    with pytest.raises(ValueError, match="compression"):
        smx.ThreadlikeTransmission(route, mode="invalid")
    rough = replace(route.elements[0], friction=smx.Attenuation(0.2))
    with pytest.raises(ValueError, match="lossless"):
        smx.ThreadlikeTransmission(rough, mode="compression")
    with pytest.raises(ValueError, match="lossless"):
        smx.Chamber(rough, area=2e-5)
    with pytest.raises(ValueError, match="outside"):
        hinged_rod().with_actuators(replace(direct, transmission=chamber))
