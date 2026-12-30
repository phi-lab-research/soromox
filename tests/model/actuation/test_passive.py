"""Check passive declarations and validation."""

from dataclasses import replace

import numpy as np
import pytest

import soromox.model as smx
from tests.cases.mechanisms import (
    Arm,
    compliant_arm,
    uniform_rod,
)


def test_arm_motor_and_coupled_passive_matrix() -> None:
    """Keep the shoulder command separate from coupled passive torque."""
    upper, forearm = compliant_arm().links
    shoulder = smx.JointSpec.revolute("shoulder", axis=(0, 0, 1))
    elbow = smx.JointSpec.revolute("elbow", axis=(0, 1, 0))
    motor = smx.ActuatorSpec(
        "motor",
        transmission=smx.CoordinateTransmission(shoulder.coordinate()),
        model=smx.DirectEffort(),
    )
    graph = smx.ModelSpec(root=upper, root_joint=shoulder, actuators=[motor]).attach(
        forearm, parent=upper.tip, joint=elbow
    )
    case = Arm()
    stiffness = np.diag(case.stiffness)
    stiffness[0, 1] = stiffness[1, 0] = -0.1
    springs = smx.CoordinateImpedance(
        "springs",
        coordinates=[shoulder.coordinate(), elbow.coordinate()],
        rest=(0, 0),
        stiffness=stiffness,
        damping=np.diag(case.damping),
    )
    assert springs.coordinates == (shoulder.coordinate(), elbow.coordinate())
    for invalid_target in (
        shoulder.coordinate(),
        shoulder,
        forearm,
        smx.JointSpec.free(),
    ):
        with pytest.raises(ValueError, match="distinct scalar coordinates"):
            replace(springs, coordinates=(shoulder.coordinate(), invalid_target))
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
        arm.with_passive_elements(
            replace(springs, coordinates=tuple(j.coordinate() for j in arm.joints))
        )
    for invalid in ([[1, 2], [2, 1]], [[1, 0], [1, 1]], [[1]], [[np.nan, 0], [0, 1]]):
        with pytest.raises(ValueError, match="damping"):
            replace(springs, damping=invalid)
    with pytest.raises(ValueError, match="rest"):
        replace(springs, rest=[0.0])


def test_strain_coordinate_validation() -> None:
    """Validate ownership before build, then bind each selector against its own basis."""
    beam = uniform_rod("beam", 0.2)
    bend = beam.strain_coordinate(component="kappa_z", mode=1, cell=1)
    element = smx.CoordinateImpedance(
        "brace",
        coordinates=(bend,),
        rest=(0.1,),
        stiffness=((0.5,),),
        damping=((0.0,),),
    )
    for changes in (
        {"cell": -1},
        {"mode": True},
        {"mode": 1.2},
        {"component": "bend"},
    ):
        with pytest.raises(ValueError):
            replace(bend, **changes)
    with pytest.raises(ValueError, match="rod link"):
        compliant_arm().root.strain_coordinate(component="kappa_z")
    with pytest.raises(ValueError, match="distinct"):
        replace(element, coordinates=(bend, replace(bend)))
    with pytest.raises(ValueError, match="outside"):
        smx.ModelSpec(uniform_rod("beam", 0.2), passive_elements=(element,))
    graph = smx.ModelSpec(beam, passive_elements=(element,))
    basis = smx.LegendreBasis(
        1, strain_components=("kappa_y", "kappa_z"), mode_counts=(1, 2)
    )
    for choice, error in (
        (smx.GVS.rigid(), "Rigid link"),
        (smx.GVS(basis=basis), "cell 1"),
        (smx.GVS(basis=replace(basis, mode_counts=(2, 1)), cells=2), "kappa_z mode 1"),
        (smx.GVS.legendre(order=1, strain_components=("kappa_x",), cells=2), "kappa_z"),
    ):
        with pytest.raises(ValueError, match=error):
            graph.build(spatial_discretization=choice)
    first = graph.build(spatial_discretization=smx.GVS(basis=basis, cells=2))
    second = graph.build(
        spatial_discretization=smx.GVS.legendre(
            order=1, cells=2, strain_components=("kappa_z",)
        )
    )
    assert first._impedance_indices[element] == (5,)
    assert second._impedance_indices[element] == (3,)


def test_joint_coordinate_selection() -> None:
    """Resolve compound motion identity and reject ambiguous selectors."""
    yaw = smx.JointSpec.revolute("yaw", axis=(0, 0, 1))
    slide = smx.JointSpec.prismatic("slide", axis=(1, 0, 0))
    wrist = smx.JointSpec.compound("wrist", motions=(yaw, slide))
    for joint in (
        wrist,
        smx.JointSpec.fixed(),
        smx.JointSpec.free(),
        smx.JointSpec.planar(),
    ):
        with pytest.raises(ValueError):
            joint.coordinate()
    with pytest.raises(ValueError):
        wrist.coordinate(motion=replace(slide))
    with pytest.raises(ValueError):
        yaw.coordinate(motion=slide)
    with pytest.raises(ValueError):
        replace(yaw.coordinate(), component="kappa_z")
    rod = uniform_rod("rod", 0.2)
    bend = rod.strain_coordinate(component="kappa_z")
    assert isinstance(bend, smx.Coordinate)
    assert isinstance(yaw.coordinate(), smx.Coordinate)
    spring = smx.CoordinateImpedance(
        "brace",
        coordinates=(bend, wrist.coordinate(motion=slide)),
        rest=(0, 0),
        stiffness=np.eye(2),
        damping=np.zeros((2, 2)),
    )
    model = smx.ModelSpec(rod, root_joint=wrist, passive_elements=(spring,)).build(
        spatial_discretization=smx.GVS.legendre(order=0, strain_components=("kappa_z",))
    )
    assert model._impedance_indices[spring] == (2, 1)
    with pytest.raises(ValueError, match="outside"):
        model.spec.with_passive_elements(
            replace(spring, coordinates=(bend, slide.coordinate()))
        )
