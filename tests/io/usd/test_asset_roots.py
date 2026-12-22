"""Verify that each standalone rod asset can be referenced at any scene path."""

from pathlib import Path

import pytest

Usd = pytest.importorskip("pxr.Usd")

_FIXTURES = Path(__file__).parent / "fixtures"


def _bindings(root: Usd.Prim) -> dict[str, list[str]]:
    """Collect ordered relationship targets relative to the selected asset.

    Args:
        root: Default prim of a standalone fixture or its reference in a scene.

    Returns:
        Relative relationship paths and their ordered targets inside this asset.
    """
    base = root.GetPath()
    bindings = {}
    for prim in Usd.PrimRange(root):
        for rel in prim.GetAuthoredRelationships():
            targets = rel.GetTargets()
            for path in targets:
                assert path.HasPrefix(base) and root.GetStage().GetPrimAtPath(path)
            bindings[str(rel.GetPath().MakeRelativePath(base))] = [
                str(path.MakeRelativePath(base)) for path in targets
            ]
    return bindings


@pytest.mark.parametrize(
    "name",
    [
        "curved-rod.usda",
        "tendon-driven-rod.usda",
        "tendon-driven-rod-with-sensor.usda",
        "tendon-driven-rod-rigid.usda",
        "two-link-rod-with-joint-inertias.usda",
        "two-link-rod-with-rigid-tool.usda",
        "two-link-rod-constant-linear-gvs.usda",
    ],
)
def test_referenced_asset(name: str) -> None:
    """Check that two references resolve independently before and after flattening.

    Args:
        name: Standalone fixture with a user-defined default prim.
    """
    filename = str(_FIXTURES / name)
    source = Usd.Stage.Open(filename)
    root = source.GetDefaultPrim()
    assert root
    expected = _bindings(root)
    assert expected

    scene = Usd.Stage.CreateInMemory()
    scene.SetDefaultPrim(scene.DefinePrim("/World", "Xform"))
    paths = ("/World/Manipulator", "/World/Environments/Env_0/Robot")
    for path in paths:
        assert scene.DefinePrim(path).GetReferences().AddReference(filename)
    for stage in (scene, Usd.Stage.Open(scene.Flatten())):
        for path in paths:
            assert _bindings(stage.GetPrimAtPath(path)) == expected
