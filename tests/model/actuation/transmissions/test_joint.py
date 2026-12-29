"""Check joint declarations and validation."""

from dataclasses import replace

import pytest

import soromox.model as smx
from tests.cases.mechanisms import (
    compliant_arm,
)


def test_compound_motion_gear_and_mixed_units() -> None:
    """Select scalar motions within a compound and require explicit conversions."""
    hinge = smx.JointSpec.revolute("hinge", axis=(0, 0, 1))
    slide = smx.JointSpec.prismatic("slide", axis=(1, 0, 0))
    wrist = smx.JointSpec.compound("wrist", motions=(hinge, slide))
    with pytest.raises(ValueError, match="coordinate_unit"):
        smx.JointTransmission.affine(joints=(hinge, slide), coefficients=(0.2, 1))
    mapping = smx.JointTransmission.affine(
        joints=(hinge, slide), coefficients=(0.2, 1), coordinate_unit="m"
    )
    assert mapping.effort_unit == "N"
    drive = smx.ActuatorSpec("cable", transmission=mapping, model=smx.DirectEffort())
    spec = smx.ModelSpec(compliant_arm().root, root_joint=wrist, actuators=(drive,))
    assert spec.build().num_control_inputs == 1
    with pytest.raises(ValueError, match="scalar"):
        smx.JointTransmission(wrist)
    with pytest.raises(ValueError, match="Gear"):
        smx.JointTransmission(hinge, gear=0.0)
    with pytest.raises(ValueError, match="nonzero"):
        replace(mapping, coefficients=(0, 0))
    with pytest.raises(ValueError, match="outside"):
        compliant_arm().with_actuators(drive)
