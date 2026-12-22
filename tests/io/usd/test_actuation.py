"""Check the draft actuator and transmission records with OpenUSD."""

from pathlib import Path

import pytest

Usd = pytest.importorskip("pxr.Usd")

_ASSET = Path(__file__).parent / "fixtures" / "tendon-driven-rod.usda"


def _target(prim: Usd.Prim, name: str) -> Usd.Prim:
    """Read one required relationship on a composed prim.

    Args:
        prim: Source record.
        name: Property name without the SoRoMoX prefix.

    Returns:
        The single resolved target in the same stage.
    """
    (path,) = prim.GetRelationship(f"soromox:{name}").GetTargets()
    target = prim.GetStage().GetPrimAtPath(path)
    assert target
    return target


@pytest.mark.parametrize(
    "variant", ["linear", "piecewiseLinear", "helical", "unconstrained", "constrained"]
)
def test_tendon_actuator(variant: str) -> None:
    """Preserve the drive, route and channel when composing and flattening.

    Args:
        variant: Routing choice authored on the flexor span.
    """
    scene = Usd.Stage.CreateInMemory()
    root = scene.DefinePrim("/World/Robot", "Xform")
    assert root.GetReferences().AddReference(str(_ASSET))
    span = root.GetChild("Flexor").GetChild("Span")
    assert span.GetVariantSet("routing").SetVariantSelection(variant)
    for stage in (scene, Usd.Stage.Open(scene.Flatten())):
        robot = stage.GetPrimAtPath(root.GetPath())
        drive = _target(robot, "actuators")
        assert drive.GetAttribute("soromox:commandUnit").Get() == "N"
        model = _target(drive, "model")
        assert model.GetAttribute("soromox:kind").Get() == "filteredTension"
        assert model.GetAttribute("soromox:timeConstant").Get() == pytest.approx(0.02)
        tendon = _target(drive, "transmission")
        assert tendon.GetAttribute("soromox:kind").Get() == "tendon"
        assert tendon.GetAttribute("soromox:tensionRef").Get() == "first"
        route = tendon.GetRelationship("soromox:route").GetTargets()
        assert route == [
            tendon.GetChild(name).GetPath() for name in ("Eye", "Span", "End")
        ]
        segment = stage.GetPrimAtPath(route[1])
        kind = segment.GetAttribute("soromox:kind").Get()
        if variant in ("constrained", "unconstrained"):
            assert kind == "shortestPath"
        else:
            assert kind == "prescribedPath"
            assert segment.GetAttribute("soromox:profile").Get() == variant
        if variant != "constrained":
            assert not segment.GetRelationship("soromox:constraint")
            continue
        lumen = _target(segment, "constraint")
        assert lumen.GetAttribute("soromox:kind").Get() == "lumen"
        assert _target(lumen, "segments") == robot.GetChild("Stem")
        region = _target(lumen, "crossSections")
        assert region.GetAttribute("soromox:kind").Get() == "section"
        assert region.GetAttribute("soromox:shape").Get() == "circle"
        assert list(region.GetAttribute("soromox:knots").Get()) == [0, 1]
        outer = region.GetAttribute("soromox:outer").Get()
        assert [tuple(size) for size in outer] == [(0.008, 0.008)] * 2
