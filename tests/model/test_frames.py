"""Check the frame binding and coordinate conventions of #325."""

import numpy as np
import pytest

import soromox.model as smx
from tests.cases.mechanisms import compliant_arm, hinged_rod


def test_offsets_follow_material_axes_and_compose_in_local_order() -> None:
    """Check that each offset composes in the preceding material axes."""
    link = hinged_rod().root
    frame = link.frame(fraction=0.5, offset_yz=(0.003, 0.002))
    turn = smx.Transform(rpy=(0, 0, np.pi / 2))
    result = frame.offset(turn).offset(smx.Transform(xyz=(0.01, 0, 0)))
    assert result.owner is link
    assert result.coordinate == 0.5
    assert result.binding is smx.FrameBinding.FRACTION
    assert frame.local_transform.xyz == (0.0, 0.003, 0.002)
    np.testing.assert_allclose(
        result.local_transform.xyz, (0, 0.013, 0.002), atol=1e-15
    )
    assert smx.world_frame.owner is None
    assert link.base.binding is smx.FrameBinding.BASE
    assert link.tip.binding is smx.FrameBinding.TIP


def test_rpy_and_inverse() -> None:
    """Verify the roll, pitch and yaw convention and inverse pose."""
    pose = smx.Transform((0.1, 0.02, 0), rpy=(0.2, 0.3, 0.4))
    x = smx.Transform(rpy=(0.2, 0, 0))
    y = smx.Transform(rpy=(0, 0.3, 0))
    z = smx.Transform(rpy=(0, 0, 0.4))
    np.testing.assert_allclose(pose.rotation, (z @ y @ x).rotation)
    np.testing.assert_allclose((pose @ pose.inverse()).matrix, np.eye(4), atol=1e-15)
    with pytest.raises(ValueError, match="rotation"):
        smx.Transform(rotation=np.diag([1, 1, -1]))


def test_one_point_per_world_and_explicit_sample_axis() -> None:
    """Accept per-world attachments and reject sample axes, including singleton axes."""
    root, child = hinged_rod().links
    values = np.array([0.0, 0.075, 0.20])
    per_world = root.frame(s=values)
    values[:] = 0.1
    assert per_world.coordinate == (0.0, 0.075, 0.20)
    spec = smx.ModelSpec(root).attach(child, parent=per_world)
    spec.with_inertias(smx.InertiaSpec("sensor", per_world, 0.1))
    assert root.frame(fraction=[[0.0, 1.0]]).coordinate == ((0.0, 1.0),)
    for samples in ([[0.2]], [[0, 0.5], [0.5, 1]]):
        frame = root.frame(fraction=samples)
        with pytest.raises(ValueError, match="sample axis"):
            smx.InertiaSpec("sensor", frame, 0.1)
        with pytest.raises(ValueError, match="sample axis"):
            smx.ModelSpec(root).attach(child, parent=frame)
        with pytest.raises(ValueError, match="sample axis"):
            spec.constrain("loop", frame, child.tip, kind="point")


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"fraction": 0.0, "s": 0.0},
        {"fraction": 1.1},
        {"s": -0.1},
        {"s": [0.0, 0.21]},
        {"s": [[0.0, np.nan]]},
        {"fraction": []},
        {"fraction": [[[0.1]]]},
    ],
)
def test_invalid_material_coordinates(kwargs: dict) -> None:
    """Reject missing, ambiguous or out-of-range material coordinates."""
    with pytest.raises(ValueError):
        hinged_rod().root.frame(**kwargs)


def test_binding_specific_fields_and_owners() -> None:
    """Require the correct owner and coordinate fields for each binding."""
    link = hinged_rod().root
    joint = smx.JointSpec.fixed()
    binding = smx.FrameBinding
    chord = smx.Frame(link, binding.CHORD, coordinate=0.4, chord_index=2)
    assert chord.offset(smx.Transform()).chord_index == 2
    with pytest.raises(ValueError, match="rod"):
        compliant_arm().root.frame(s=0.1)
    for owner, kind, coordinate, index in [
        (joint, binding.TIP, None, None),
        (link, binding.CHILD_ANCHOR, None, None),
        (link, binding.WORLD, None, None),
        (link, binding.BASE, 1.0, None),
        (link, binding.CHORD, 0.5, None),
        (link, binding.CHORD, None, 0),
        (link, binding.CHORD, 1.1, 0),
        (link, binding.CHORD, 0.5, -1),
        (link, binding.ABSCISSA, 0.1, 0),
    ]:
        with pytest.raises(ValueError):
            smx.Frame(owner, kind, coordinate=coordinate, chord_index=index)
