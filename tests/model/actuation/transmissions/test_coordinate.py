"""Check coordinate transmissions and validation."""

from dataclasses import replace

import pytest

import soromox.model as smx
from tests.cases.mechanisms import (
    compliant_arm,
    uniform_rod,
)


def test_compound_motion_gear_and_mixed_units() -> None:
    """Select scalar motions within a compound and require explicit conversions."""
    hinge = smx.JointSpec.revolute("hinge", axis=(0, 0, 1))
    slide = smx.JointSpec.prismatic("slide", axis=(1, 0, 0))
    wrist = smx.JointSpec.compound("wrist", motions=(hinge, slide))
    selectors = (wrist.coordinate(motion=hinge), wrist.coordinate(motion=slide))
    assert smx.CoordinateTransmission(selectors[0]).effort_unit == "Nm"
    assert smx.CoordinateTransmission(selectors[1]).effort_unit == "N"
    with pytest.raises(ValueError, match="coordinate_unit"):
        smx.CoordinateTransmission.affine(coordinates=selectors, coefficients=(0.2, 1))
    mapping = smx.CoordinateTransmission.affine(
        coordinates=selectors, coefficients=(0.2, 1), coordinate_unit="m"
    )
    assert mapping.effort_unit == "N"
    drive = smx.ActuatorSpec("cable", transmission=mapping, model=smx.DirectEffort())
    spec = smx.ModelSpec(compliant_arm().root, root_joint=wrist, actuators=(drive,))
    assert spec.build().num_control_inputs == 1
    with pytest.raises(ValueError, match="scalar"):
        smx.CoordinateTransmission(wrist)
    with pytest.raises(ValueError, match="Gear"):
        smx.CoordinateTransmission(hinge.coordinate(), gear=0.0)
    with pytest.raises(ValueError, match="nonzero"):
        replace(mapping, coefficients=(0, 0))
    with pytest.raises(ValueError, match="outside"):
        compliant_arm().with_actuators(drive)


def test_strain_targets_resolve_at_build() -> None:
    """Keep link, cell and mode selectors until the strain basis is known."""
    rod = uniform_rod("rod", 0.2)
    mode = rod.strain_coordinate(component="kappa_z", mode=1, cell=1)
    with pytest.raises(ValueError, match="coordinate_unit"):
        smx.CoordinateTransmission(mode)
    with pytest.raises(ValueError, match="distinct"):
        smx.CoordinateTransmission.affine(
            coordinates=(mode, mode), coefficients=(1.0, -1.0), coordinate_unit="rad"
        )
    mapping = smx.CoordinateTransmission(mode, gear=-0.2, coordinate_unit="rad")
    drive = smx.ActuatorSpec("bend", transmission=mapping, model=smx.DirectEffort())
    with pytest.raises(ValueError, match="outside"):
        compliant_arm().with_actuators(drive)
    spec = smx.ModelSpec(rod, actuators=(drive,))
    with pytest.raises(ValueError, match="Rigid link"):
        spec.build(spatial_discretization=smx.GVS.rigid())
    with pytest.raises(ValueError, match="cell"):
        spec.build(spatial_discretization=smx.GVS.legendre(order=1))
    with pytest.raises(ValueError, match="mode"):
        spec.build(spatial_discretization=smx.GVS.legendre(order=0, cells=2))
    model = spec.build(
        spatial_discretization=smx.GVS.legendre(
            order=1, cells=2, strain_components=("kappa_z",)
        )
    )
    assert model[mode].q == slice(3, 4)
