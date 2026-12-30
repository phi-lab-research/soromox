"""Physical graph examples and ownership rules from #325."""

from dataclasses import FrozenInstanceError
from math import cos, sin

import numpy as np
import pytest

import soromox.model as smx
from tests.cases.mechanisms import (
    Arm,
    MixedRod,
    compliant_arm,
    filtered_flexor,
    hinged_rod,
)


def test_hinged_rod_with_distinct_joint_sides_and_sensor() -> None:
    """Check the two mount transforms and three distinct inertia attachments."""
    model = hinged_rod()
    proximal, distal = model.links
    mount, hinge = model.joints
    assert mount.kind == "fixed"
    assert model.connections == (smx.Connection(proximal.tip, distal, joint=hinge),)
    case = MixedRod()
    angle = case.parent_yaw
    neutral = hinge.parent_xform @ hinge.child_xform.inverse()
    np.testing.assert_allclose(
        neutral.matrix,
        [
            [cos(angle), -sin(angle), 0, case.parent_x - case.child_x * cos(angle)],
            [sin(angle), cos(angle), 0, -case.child_x * sin(angle)],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ],
    )
    housing = smx.InertiaSpec(
        "housing",
        hinge.parent_anchor,
        0.12,
        com=(-0.01, 0, 0),
        inertia_com=smx.diagonal_inertia(3e-5, 4e-5, 4e-5),
    )
    collar = smx.InertiaSpec(
        "collar",
        hinge.child_anchor,
        0.08,
        com=(0.02, 0, 0),
        inertia_com=smx.diagonal_inertia(1e-5, 2e-5, 2e-5),
    )
    sensor = smx.InertiaSpec("sensor", proximal.frame(s=0.075), 0.05)
    loaded = model.with_inertias(housing, collar, sensor)
    assert not model.inertias
    assert loaded.inertias == (housing, collar, sensor)
    assert housing.frame == smx.Frame(hinge, smx.FrameBinding.PARENT_ANCHOR)
    assert collar.frame == smx.Frame(hinge, smx.FrameBinding.CHILD_ANCHOR)
    assert sensor.frame == smx.Frame(
        proximal, smx.FrameBinding.ABSCISSA, coordinate=0.075
    )
    assert loaded.joints == model.joints


def test_compliant_arm() -> None:
    """Check body properties and passive parameters in joint order."""
    graph = compliant_arm()
    inputs = Arm()
    upper, forearm = graph.links
    assert upper.tip_transform.xyz == (inputs.upper_length, 0, 0)
    assert graph.connections[0].parent == upper.tip
    assert forearm.mass == inputs.forearm_mass
    assert forearm.com == (inputs.forearm_com, 0, 0)
    np.testing.assert_array_equal(forearm.inertia_com, np.diag(inputs.forearm_inertia))
    assert graph.gravity == (0.0, 0.0, -inputs.gravity)
    assert tuple(j.axis for j in graph.joints) == ((0, 0, 1), (0, 1, 0))
    assert tuple(j.stiffness for j in graph.joints) == inputs.stiffness
    assert tuple(j.damping for j in graph.joints) == inputs.damping


@pytest.mark.parametrize("kind", ["point", "weld"])
def test_branch_and_close_without_reparenting(kind: str) -> None:
    """Close a Y branch while preserving the original tree and its link order."""
    trunk, left = hinged_rod().links
    right = hinged_rod().links[1]
    assert left.name == right.name and left != right
    fork = trunk.frame(fraction=0.75)
    tree = smx.ModelSpec(trunk).attach(left, parent=fork).attach(right, parent=fork)
    loop = tree.constrain("bridge", left.tip, right.tip, kind=kind)
    assert not tree.closures
    assert tree.links == loop.links == (trunk, left, right)
    assert loop.connections == tree.connections
    assert len(set(loop.joints)) == 3
    assert all(j.kind == "fixed" for j in loop.joints)
    assert loop.closures == (smx.Closure("bridge", left.tip, right.tip, kind),)
    with pytest.raises(FrozenInstanceError):
        left.length = 1.0


def test_compound_order_identity_pivot_and_ownership() -> None:
    """Preserve pivot order and reject repeated or externally mounted inner motions."""
    proximal, distal = hinged_rod().links
    pivot = smx.Transform(xyz=(0.01, 0, 0))
    yaw = smx.JointSpec.revolute("yaw", axis=(0, 0, 1), limits=(-0.5, 0.5))
    tilt = smx.JointSpec.revolute(
        "tilt", axis=(0, 1, 0), parent_xform=pivot, child_xform=pivot
    )
    motions = [yaw, tilt]
    wrist = smx.JointSpec.compound("wrist", motions=motions)
    motions.reverse()
    base = smx.JointSpec.free()
    graph = smx.ModelSpec(proximal, root_joint=base).attach(
        distal, parent=proximal.tip, joint=wrist
    )
    assert graph.joints == (base, wrist)
    assert graph.joints[1].motions == (yaw, tilt)
    assert wrist.motions[0].limits == (-0.5, 0.5)
    assert wrist.motions[1].parent_xform == pivot
    graph.with_inertias(smx.InertiaSpec("collar", wrist.child_anchor, 0.08))
    with pytest.raises(ValueError, match="owner"):
        graph.with_inertias(smx.InertiaSpec("collar", tilt.child_anchor, 0.08))
    with pytest.raises(ValueError, match="only once"):
        graph.attach(hinged_rod().root, parent=distal.tip, joint=yaw)
    with pytest.raises(ValueError, match="distinct"):
        smx.JointSpec.compound("bad", motions=[yaw, yaw])
    with pytest.raises(ValueError, match="scalar"):
        smx.JointSpec.compound("bad", motions=[yaw, base])
    with pytest.raises(ValueError, match="pivot"):
        smx.JointSpec.compound("bad", motions=[yaw, hinged_rod().joints[1]])


def test_invalid_primary_edges_and_disconnected_cycle() -> None:
    """Reject duplicate parents, foreign links and disconnected primary cycles."""
    tree = hinged_rod()
    root, child = tree.links
    other = hinged_rod().root
    with pytest.raises(ValueError, match="multiple primary"):
        tree.attach(child, parent=root.base)
    with pytest.raises(ValueError, match="cycle"):
        tree.attach(root, parent=child.tip)
    with pytest.raises(ValueError, match="outside"):
        smx.ModelSpec(root).attach(child, parent=other.tip)
    with pytest.raises(ValueError, match="cycle"):
        smx.ModelSpec(
            root,
            connections=[
                smx.Connection(child.tip, other),
                smx.Connection(other.tip, child),
            ],
        )
    for mount in (smx.JointSpec.free(), smx.JointSpec.planar()):
        with pytest.raises(ValueError, match="root"):
            tree.attach(other, parent=child.tip, joint=mount)


def test_bulk_edges_support_unordered_input_and_copy_the_container() -> None:
    """Preserve declaration order independently of the input list and tree order."""
    a, b = hinged_rod().links
    c = hinged_rod().root
    edges = [smx.Connection(b.tip, c), smx.Connection(a.tip, b)]
    spec = smx.ModelSpec(a, connections=edges)
    edges.clear()
    assert spec.links == (a, c, b)
    assert spec.connections[0].parent.owner is b


def test_invalid_closure_and_inertia_owners() -> None:
    """Reject foreign frames, world mounts and repeated inertia attachments."""
    tree = hinged_rod()
    other = hinged_rod()
    with pytest.raises(ValueError, match="owner"):
        tree.constrain("bridge", tree.root.tip, other.root.tip, kind="point")
    with pytest.raises(ValueError, match="owner"):
        tree.with_inertias(
            smx.InertiaSpec("foreign", other.joints[1].parent_anchor, 0.1)
        )
    with pytest.raises(ValueError, match="world"):
        tree.with_inertias(smx.InertiaSpec("base", tree.root_joint.parent_anchor, 0.1))
    with pytest.raises(ValueError, match="link or joint"):
        smx.InertiaSpec("world", smx.world_frame, 0.1)
    body = smx.InertiaSpec("payload", tree.root.tip, 0.1)
    with pytest.raises(ValueError, match="only once"):
        tree.with_inertias(body, body)


def test_coordinate_constraint_relation() -> None:
    """Require an explicit relation when prescribing a scalar coordinate."""
    joint = compliant_arm().joints[1].coordinate()
    with pytest.raises(TypeError, match="relation"):
        smx.CoordinateConstraint("hold", joint, 0.0)
    with pytest.raises(ValueError, match="constraint"):
        smx.CoordinateConstraint("hold", joint, 0.0, relation="unknown")
    hold = smx.CoordinateConstraint("hold", joint, 0.0, relation="equal")
    assert hold.relation == "equal"


def test_transmission_constraint_relation() -> None:
    """Distinguish a fixed tendon length from either displacement bound."""
    tendon = filtered_flexor().actuators[0]
    with pytest.raises(TypeError, match="relation"):
        smx.TransmissionCoordinateConstraint("length", tendon, -0.2)
    for relation in ("equal", "lower", "upper"):
        row = smx.TransmissionCoordinateConstraint(
            "length", tendon, -0.2, relation=relation
        )
        assert row.relation == relation


def test_missing_constraint_strain_mode() -> None:
    """Reject an unavailable mode when the spatial basis is resolved."""
    tree = hinged_rod()
    coordinate = tree.links[0].strain_coordinate(component="kappa_y", mode=2)
    lock = smx.CoordinateConstraint("lock", coordinate, 0.0, relation="equal")
    with pytest.raises(ValueError, match="Missing kappa_y mode 2"):
        tree.with_constraints(lock).build(
            spatial_discretization=smx.GVS.legendre(order=0)
        )
