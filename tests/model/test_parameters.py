"""Verify field identities and shapes before allocating world data."""

from dataclasses import replace

import pytest

import soromox.model as smx
from tests.cases.mechanisms import compliant_arm, filtered_flexor, hinged_rod


def test_link_fields_preserve_explicit_entity_axis() -> None:
    """Use one key per build, ordered handle tuple, field and axis convention."""
    spec = hinged_rod()
    proximal, distal = spec.links
    model = spec.build(spatial_discretization=smx.GVS.rigid())
    params = model.parameters
    field = params[proximal].density
    assert field.owner is model and field.name == "density"
    assert field.shape == ()
    assert params[proximal,].density.shape == (1,)
    assert params[proximal, distal].density.shape == (2,)
    assert params[distal, proximal].length.selection.entities == (
        model[distal],
        model[proximal],
    )
    assert params[proximal, distal].reference_strain.shape == (2, 6)
    assert params[proximal].young_modulus.shape == ()
    assert params[proximal].cross_section_height.shape == ()
    assert params[distal].cross_section_radius.shape == ()
    keys = {field: 1, params[proximal,].density: 2}
    assert keys[params[model[proximal]].density] == 1
    assert keys[params[model[proximal],].density] == 2
    other = spec.build(spatial_discretization=smx.GVS.rigid())
    assert other.parameters[proximal].density not in keys
    with pytest.raises(ValueError, match="cross_section_height"):
        _ = params[proximal, distal].cross_section_height
    with pytest.raises(ValueError, match="mass"):
        _ = params[proximal].mass
    with pytest.raises(ValueError, match="Duplicate"):
        params[proximal, model[proximal]]
    with pytest.raises(TypeError, match="same entity kind"):
        params[proximal, spec.joints[1]]
    with pytest.raises(AttributeError):
        _ = params[proximal].unknown_field


def test_profile_fields_keep_the_knot_axis() -> None:
    """Reject rectangular fields with different numbers of values per link."""
    spec = hinged_rod()
    root = spec.root
    section = smx.CrossSection.elliptical(semi_major=0.02, semi_minor=0.01)
    tapered = smx.LinkSpec(
        "profile",
        length=0.1,
        material=root.material,
        density=1000,
        cross_section=smx.CrossSectionProfile((0, 0.4, 1), (section, section, section)),
    )
    model = spec.attach(tapered, parent=root.tip).build(
        spatial_discretization=smx.GVS.rigid()
    )
    params = model.parameters
    assert params[tapered].cross_section_semi_major.shape == (3,)
    assert params[tapered,].cross_section_semi_minor.shape == (1, 3)
    with pytest.raises(ValueError, match="Incompatible shapes"):
        _ = params[root, tapered].cross_section_angle


def test_joint_and_body_fields() -> None:
    """Keep body inputs separate from attachments and scalar joint properties."""
    spec = compliant_arm()
    shoulder, elbow = spec.joints
    housing = smx.InertiaSpec("housing", elbow.parent_anchor, 0.12)
    collar = smx.InertiaSpec("collar", elbow.child_anchor, 0.08)
    model = spec.with_inertias(housing, collar).build()
    params = model.parameters
    assert model[housing].frame == model[elbow].parent_anchor
    assert model[collar].frame == model[elbow].child_anchor
    assert params[elbow].axis.shape == (3,)
    assert params[elbow, shoulder].axis.shape == (2, 3)
    assert params[elbow, shoulder].stiffness.shape == (2,)
    assert params[spec.root].mass.shape == ()
    assert params[model[housing], collar].com.shape == (2, 3)
    assert params[spec.links].inertia_com.shape == (2, 3, 3)
    with pytest.raises(ValueError, match="density"):
        _ = params[spec.root].density
    with pytest.raises(ValueError, match="pitch"):
        _ = params[shoulder].pitch
    with pytest.raises(TypeError):
        params[spec.root, housing]


def test_filter_and_custom_fields() -> None:
    """Resolve custom parameter widths and reject missing or incompatible units."""
    spec = filtered_flexor()
    drive = spec.actuators[0]
    model = spec.build(spatial_discretization=smx.GVS.rigid())
    assert model.parameters[drive].time_constant.shape == ()
    with pytest.raises(ValueError, match="axis"):
        _ = model.parameters[spec.root_joint].axis

    arm = compliant_arm()
    shoulder, elbow = arm.joints
    gain = smx.FieldSpec("gain", "1", (1, 2))
    actuator_model = smx.CustomActuatorModel(
        name="motor",
        version="1",
        parameters=(gain,),
        command_units=("V",),
        effort_units=("Nm",),
    )
    first = smx.ActuatorSpec(
        "first",
        transmission=smx.FixedRatioTransmission(shoulder.coordinate()),
        model=actuator_model,
    )
    second = smx.ActuatorSpec(
        "second",
        transmission=smx.FixedRatioTransmission(elbow.coordinate()),
        model=actuator_model,
    )
    params = arm.with_actuators(first, second).build().parameters
    assert params[first].gear.shape == ()
    assert params[first, second].custom_parameter("gain").shape == (2, 2)
    with pytest.raises(ValueError, match="Unknown custom"):
        params[first].custom_parameter("current")
    for different in (
        replace(actuator_model, version="2"),
        replace(actuator_model, name="another_motor"),
        replace(actuator_model, parameters=(replace(gain, unit="V"),)),
        replace(actuator_model, parameters=(replace(gain, values=(1,)),)),
    ):
        other = replace(second, model=different)
        params = arm.with_actuators(first, other).build().parameters
        with pytest.raises(ValueError, match="Incompatible custom"):
            params[first, other].custom_parameter("gain")
