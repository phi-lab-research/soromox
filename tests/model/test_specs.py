"""Physical constraints on the authoring values of #325."""

import inspect
from dataclasses import fields

import numpy as np
import pytest

import soromox.model as smx
from tests.cases.mechanisms import hinged_rod


@pytest.mark.parametrize(
    ("mass", "tensor"),
    [
        (-1.0, np.eye(3)),
        (np.inf, np.eye(3)),
        (0.0, np.eye(3)),
        (1.0, np.eye(2)),
        (1.0, np.diag([1.0, np.nan, 1.0])),
        (1.0, np.diag([1.0, 1.0, -1.0])),
        (1.0, np.diag([1.0, 1.0, 3.0]) * 1e-20),
        (1.0, np.triu(np.ones((3, 3)))),
        # Valid diagonal alone, invalid principal moments after diagonalization.
        (1.0, [[1.0, 0.8, 0], [0.8, 1.0, 0], [0, 0, 1.0]]),
    ],
)
def test_reject_invalid_central_inertia_for_links_and_attachments(
    mass: float, tensor: np.ndarray | list
) -> None:
    """Reject invalid mass properties on links and attached bodies alike."""
    frame = hinged_rod().root.tip
    with pytest.raises(ValueError):
        smx.LinkSpec("body", mass=mass, inertia_com=tensor)
    with pytest.raises(ValueError):
        smx.InertiaSpec("body", frame, mass, inertia_com=tensor)


def test_defensive_copies_of_body_values() -> None:
    """Copy mutable inputs before storing mass properties."""
    com = [0.1, 0, 0]
    tensor = np.diag([0.01, 0.02, 0.03])
    link = smx.LinkSpec("link", mass=1.0, com=com, inertia_com=tensor)
    body = smx.InertiaSpec("payload", link.tip, 0.3, com=com, inertia_com=tensor)
    tensor[:] = 0
    com[0] = 0.4
    assert link.com == body.com == (0.1, 0.0, 0.0)
    assert (
        link.inertia_com == body.inertia_com == smx.diagonal_inertia(0.01, 0.02, 0.03)
    )


def test_rod_physical_data_are_separate_from_body_inertia() -> None:
    """Validate rod geometry separately from prescribed body properties."""
    link = hinged_rod().root
    assert link.reference_strain == (0, 0, 0, 1, 0, 0)
    assert link.mass is None
    assert link.cross_section == smx.CrossSection.rectangular(height=0.012, width=0.008)
    rod = {
        "length": 0.2,
        "density": 1000.0,
        "cross_section": link.cross_section,
        "material": link.material,
    }
    for override in [
        {"length": 0},
        {"density": -1},
        {"mass": 1.0},
        {"tip": (1, 0, 0)},
        {"reference_strain": [0] * 5},
        {"strain_plane": "xy", "reference_strain": (1, 0, 0, 1, 0, 0)},
    ]:
        with pytest.raises(ValueError):
            smx.LinkSpec("invalid", **(rod | override))
    with pytest.raises(ValueError):
        smx.CrossSection.circular(radius=-0.1)
    with pytest.raises(ValueError):
        smx.IsotropicMaterial(1e6, 0.6)


def test_scalar_joint_options_and_order() -> None:
    """Preserve the axis and parameters of each scalar motion."""
    axis = [1.0, 0.0, 0.0]
    slide = smx.JointSpec.prismatic(
        "slide", axis=axis, limits=[0, 0.4], initial_position=0.1
    )
    screw = smx.JointSpec.screw("drive", axis=axis, pitch=0.002, armature=0.1)
    axis[0] = 0.0
    assert slide.axis == screw.axis == (1.0, 0.0, 0.0)
    assert slide.limits == (0.0, 0.4)
    assert slide.initial_position == 0.1
    assert screw.pitch == 0.002
    assert screw.armature == 0.1
    assert smx.JointSpec.compound("pair", motions=[slide, screw]).motions == (
        slide,
        screw,
    )


@pytest.mark.parametrize(
    "options",
    [
        {"axis": (0, 0, 2)},
        {"limits": (1, 1)},
        {"damping": -0.1},
        {"stiffness": -0.1},
        {"armature": -0.1},
        {"rest": np.nan},
    ],
)
def test_invalid_joint_values(options: dict) -> None:
    """Reject invalid scalar joint inputs."""
    with pytest.raises(ValueError):
        smx.JointSpec.revolute("joint", **({"axis": (0, 1, 0)} | options))


def test_pitch_is_specific_to_screw_motion() -> None:
    """Reject pitch at both the revolute factory and the generic constructor."""
    with pytest.raises(TypeError, match="pitch"):
        smx.JointSpec.revolute("hinge", axis=(0, 0, 1), pitch=0.01)
    with pytest.raises(ValueError, match="pitch"):
        smx.JointSpec("hinge", "revolute", axis=(0, 0, 1), pitch=0.01)


@pytest.mark.parametrize("kind", ["revolute", "prismatic", "screw"])
def test_scalar_joint_factories_preserve_shared_options(kind: str) -> None:
    """Keep anchors, bounds, compliance and initial conditions on each joint."""
    options = {
        "parent_xform": smx.Transform(xyz=(0.1, 0, 0)),
        "child_xform": smx.Transform(xyz=(0, 0.02, 0)),
        "axis": (0, 1, 0),
        "limits": (-0.3, 0.2),
        "rest": 0.01,
        "stiffness": 1.5,
        "damping": 0.1,
        "armature": 0.004,
        "initial_position": 0.05,
        "initial_velocity": -0.2,
    }
    if kind == "screw":
        options["pitch"] = 0.002
    joint = getattr(smx.JointSpec, kind)("joint", **options)
    assert joint.kind == kind
    for name, value in options.items():
        assert getattr(joint, name) == value


def test_joint_factories_follow_field_order() -> None:
    """Keep shared options in the same relative order across joint families."""
    field_names = [field.name for field in fields(smx.JointSpec)]
    for name, member in vars(smx.JointSpec).items():
        if isinstance(member, classmethod) and not name.startswith("_"):
            parameters = inspect.signature(getattr(smx.JointSpec, name)).parameters
            assert list(parameters) == [
                key for key in field_names if key in parameters
            ], name
