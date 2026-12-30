"""Check build identity and ordered mechanical and actuator selections."""

from dataclasses import FrozenInstanceError, replace
from itertools import combinations_with_replacement

import numpy as np
import pytest

import soromox.model as smx
from tests.cases.mechanisms import compliant_arm, filtered_flexor, hinged_rod

_BEND = smx.GVS.legendre(order=0, strain_components=("kappa_z",))
_LINEAR = smx.GVS.legendre(order=1, strain_components=("kappa_z",))


def test_free_root_all_inclusive_endpoint_pairs() -> None:
    """Compare every nonempty directed interval against independent q and v blocks."""
    spec = replace(hinged_rod(), root_joint=smx.JointSpec.free())
    proximal, distal = spec.links
    base, hinge = spec.joints
    model = spec.build(spatial_discretization={proximal: _BEND, distal: _LINEAR})
    handles = (base, proximal, hinge, distal)
    q = (0, 7, 8, 9, 11)
    v = (0, 6, 7, 8, 10)
    for i, j in combinations_with_replacement(range(4), 2):
        chain = model[handles[i] : handles[j]]
        assert isinstance(chain, smx.Chain)
        assert chain.owner is model
        assert model[chain] is chain
        assert chain.items == tuple(model[h] for h in handles[i : j + 1])
        assert chain == model[model[handles[i]] : model[handles[j]]]
        assert chain.q_indices == tuple(range(q[i], q[j + 1]))
        assert chain.v_indices == tuple(range(v[i], v[j + 1]))
        assert chain.q_offsets == tuple(k - q[i] for k in q[i : j + 2])
        assert chain.v_offsets == tuple(k - v[i] for k in v[i : j + 2])
        assert chain.num_generalized_coordinates == q[j + 1] - q[i]
        assert chain.num_generalized_velocities == v[j + 1] - v[i]

    arm = model[proximal:distal]
    assert arm.links == (model[proximal], model[distal])
    assert arm.joints == (model[hinge],)
    assert model.incoming_joint(proximal) == model[base]
    assert model.incoming_joint(model[distal]) == model[hinge]
    assert model[hinge].layout is model.joint_layouts[1]
    assert model[distal].layout is model.link_layouts[1]
    with pytest.raises(FrozenInstanceError):
        arm.items = ()


def test_tuple_order_offsets_and_disjoint_writes() -> None:
    """Use the six-coordinate hinged arm and scatter columns in request order."""
    spec = hinged_rod()
    proximal, distal = spec.links
    hinge = spec.joints[1]
    model = spec.build(
        spatial_discretization={
            proximal: smx.GVS.legendre(
                order=0, cells=2, strain_components=("kappa_z",)
            ),
            distal: smx.GVS.legendre(order=2, strain_components=("kappa_z",)),
        }
    )
    links = model[proximal, distal]
    assert links.q_indices == (0, 1, 3, 4, 5)
    assert links.q_offsets == (0, 2, 5)
    assert model[proximal, hinge, distal].items == model[proximal:distal].items
    selected = model[model[distal], hinge]
    assert selected.q_indices == (3, 4, 5, 2)
    assert selected.v_offsets == (0, 3, 4)
    assert model[hinge:distal, proximal].q_indices == (2, 3, 4, 5, 0, 1)
    assert model[distal, model[proximal:hinge]].q_indices == (3, 4, 5, 0, 1, 2)
    q = np.zeros((2, model.num_generalized_coordinates))
    q[:, selected.q_indices] = [[1, 2, 3, 4], [5, 6, 7, 8]]
    np.testing.assert_array_equal(q, [[0, 0, 4, 1, 2, 3], [0, 0, 8, 5, 6, 7]])
    for key in (
        (distal, model[distal]),
        (slice(proximal, hinge), slice(hinge, distal)),
        (model[proximal:distal], hinge),
    ):
        with pytest.raises(ValueError, match="overlapping"):
            model[key]


def test_branch_path_skips_siblings_and_ignores_closures() -> None:
    """Keep the left weld in the chain and skip the left column on the right."""
    spec = hinged_rod()
    proximal, distal = spec.links
    left, right = hinged_rod().links
    knuckle = smx.JointSpec.revolute("knuckle", axis=(0, 0, 1))
    tree = spec.attach(left, parent=distal.tip).attach(
        right, parent=distal.tip, joint=knuckle
    )
    tree = tree.constrain("bridge", left.tip, right.tip, kind="point")
    model = tree.build(
        spatial_discretization={
            proximal: _BEND,
            distal: _BEND,
            left: _BEND,
            right: _LINEAR,
        }
    )
    assert model.num_generalized_coordinates == model.num_generalized_velocities == 7
    assert model[proximal:left].q_indices == (0, 1, 2, 3)
    assert model[proximal:left].q_offsets == (0, 1, 2, 3, 3, 4)
    assert model[proximal:right].q_indices == (0, 1, 2, 4, 5, 6)
    assert model[distal:right].v_indices == (2, 4, 5, 6)
    assert model[right:right].q_indices == (5, 6)
    weld = model.incoming_joint(left)
    assert model[weld:weld].v_offsets == (0, 0)
    assert model[weld:weld].q_indices == ()
    assert model[knuckle:right].joints == (model[knuckle],)
    for key in (
        slice(left, right),
        slice(right, left),
        slice(right, proximal),
        slice(left, weld),
    ):
        with pytest.raises(ValueError, match="directed primary path"):
            model[key]
    for key in (slice(None, distal), slice(left, None), slice(proximal, distal, 1)):
        with pytest.raises(ValueError, match="both endpoints"):
            model[key]
    with pytest.raises(ValueError, match="Duplicate"):
        model[weld, weld]
    with pytest.raises(TypeError):
        model[tree.closures[0]]


def test_compound_with_rigid_links_and_planar_root() -> None:
    """Preserve all compound motions while keeping the empty body blocks."""
    upper, lower = compliant_arm().links
    yaw = smx.JointSpec.revolute("yaw", axis=(0, 0, 1))
    slide = smx.JointSpec.prismatic("slide", axis=(1, 0, 0))
    wrist = smx.JointSpec.compound("wrist", motions=(yaw, slide))
    mount = smx.JointSpec.planar()
    spec = smx.ModelSpec(upper, root_joint=mount).attach(
        lower, parent=upper.tip, joint=wrist
    )
    model = spec.build()
    assert model[upper:lower].q_indices == (3, 4)
    assert model[mount:lower].v_offsets == (0, 3, 3, 5, 5)
    assert model[lower, upper].q_indices == ()
    assert model[lower, upper].v_offsets == (0, 0, 0)
    with pytest.raises(ValueError, match="outside"):
        model[yaw]


def test_scalar_coordinates_with_free_root() -> None:
    """Preserve distinct configuration and velocity offsets and reject overlaps."""
    spec = replace(hinged_rod(), root_joint=smx.JointSpec.free())
    proximal, distal = spec.links
    joint = spec.joints[1]
    model = spec.build(spatial_discretization=_LINEAR)
    bend = distal.strain_coordinate(component="kappa_z", mode=1)
    selected = model[bend, joint.coordinate()]
    assert selected.q_indices == (11, 9)
    assert selected.v_indices == (10, 8)
    assert model[model[bend]].spec is distal
    assert model[bend].q == slice(11, 12)
    assert model[bend].v == slice(10, 11)
    assert model[joint.coordinate()].q == slice(9, 10)
    assert model[joint.coordinate()].v == slice(8, 9)
    with pytest.raises(ValueError, match="overlapping"):
        model[proximal:distal, bend]
    with pytest.raises(ValueError, match="another model"):
        spec.build(spatial_discretization=_LINEAR)[model[bend]]
    with pytest.raises(ValueError, match="Duplicate"):
        model.parameters[joint, joint.coordinate()]


def test_frames_and_build_ownership() -> None:
    """Preserve frame bindings and distinguish two builds of the same graph."""
    spec = filtered_flexor()
    link = spec.root
    drive = spec.actuators[0]
    frame = link.frame(s=0.075, offset_yz=(0.002, 0))
    sensor = smx.InertiaSpec("sensor", frame, 0.05)
    spec = spec.with_inertias(sensor)
    model = spec.build(spatial_discretization=_BEND)
    other = spec.build(spatial_discretization=_BEND)
    view = model[link]
    assert view.spec is link and view.owner is model
    assert view.base.owner is view and view.tip.owner is view
    assert view.frame(fraction=[[0.1, 0.9]]).coordinate == ((0.1, 0.9),)
    assert model[sensor].frame == view.frame(s=0.075, offset_yz=(0.002, 0))
    assert model[sensor].frame != other[sensor].frame
    joint = model.incoming_joint(view)
    assert joint.parent_anchor.owner is joint
    assert joint.child_anchor.owner is joint
    with pytest.raises(FrozenInstanceError):
        view.owner = other
    for handle in (link, spec.root_joint, drive, sensor):
        assert model[model[handle]] == model[handle]
        assert model[handle] != other[handle]
        with pytest.raises(ValueError, match="another model"):
            model[other[handle]]
        with pytest.raises(ValueError, match="another model"):
            model.parameters[other[handle]]
    for selection in (other[link:link], other[link,], other[drive,]):
        with pytest.raises(ValueError, match="another model"):
            model[selection]
    with pytest.raises(ValueError, match="another model"):
        model[joint : other[link]]
    with pytest.raises(ValueError, match="outside"):
        model[filtered_flexor().root]
    with pytest.raises(TypeError):
        model[drive:link]
    with pytest.raises(TypeError):
        model[link, drive]
    with pytest.raises(ValueError, match="at least one"):
        model[()]


def test_command_and_memory_maps() -> None:
    """Gather stateless, filtered and custom drives with different widths."""
    spec = filtered_flexor()
    filtered = spec.actuators[0]
    arm = compliant_arm()
    shoulder, elbow = arm.joints
    spec = spec.attach(arm.root, parent=spec.root.tip, joint=shoulder)
    spec = spec.attach(arm.links[1], parent=arm.root.tip, joint=elbow)
    motor = smx.ActuatorSpec(
        "motor",
        transmission=smx.FixedRatioTransmission(shoulder.coordinate()),
        model=smx.DirectEffort(),
    )
    actuator_model = smx.CustomActuatorModel(
        name="driver",
        version="1",
        command_units=("V", "V"),
        effort_units=("Nm",),
        state=(
            smx.FieldSpec("current", "A", (0, 0)),
            smx.FieldSpec("temperature", "K", (293,)),
        ),
    )
    driver = smx.ActuatorSpec(
        "driver",
        transmission=smx.FixedRatioTransmission(elbow.coordinate()),
        model=actuator_model,
        command_filter=smx.FirstOrderFilter(0.01),
    )
    model = spec.with_actuators(filtered, motor, driver).build(
        spatial_discretization=_BEND
    )
    assert model.num_control_inputs == 4
    assert model.num_actuator_states == 6
    assert model.parameters[driver, filtered].time_constant.shape == (2,)
    with pytest.raises(ValueError, match="time_constant"):
        _ = model.parameters[motor].time_constant
    assert model[motor].actuator_state == slice(1, 1)
    assert model[driver].u == slice(2, 4)
    assert model[driver].actuator_state == slice(1, 6)
    selected = model[model[driver], motor, filtered]
    assert selected.owner is model
    assert selected.u_indices == (2, 3, 1, 0)
    assert selected.u_offsets == (0, 2, 3, 4)
    assert selected.actuator_state_indices == (1, 2, 3, 4, 5, 0)
    assert selected.actuator_state_offsets == (0, 5, 5, 6)
    assert model[motor, driver].u_offsets == (0, 1, 3)
    assert model[motor,].actuator_state_indices == ()
    with pytest.raises(ValueError, match="Duplicate"):
        model[driver, model[driver]]


def test_handle_identity_with_repeated_names_and_unordered_edges() -> None:
    """Resolve handles by identity in traversal order even for identical names."""
    root, child, tip = (hinged_rod().root for _ in range(3))
    first = smx.JointSpec.revolute("hinge", axis=(0, 0, 1))
    second = smx.JointSpec.revolute("hinge", axis=(0, 0, 1))
    spec = smx.ModelSpec(
        root,
        connections=(
            smx.Connection(child.tip, tip, joint=second),
            smx.Connection(root.tip, child, joint=first),
        ),
    )
    model = spec.build(spatial_discretization=_BEND)
    assert spec.links == (root, tip, child)
    assert model[child].index == model[first].index == 1
    assert model[tip].index == model[second].index == 2
    assert model.incoming_joint(tip) == model[second]
    assert model[child:tip].q_indices == (2, 3, 4)
    assert model[second, first].q_indices == (3, 1)
    assert model.parameters[child].length != model.parameters[tip].length
