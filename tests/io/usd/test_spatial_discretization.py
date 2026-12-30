"""Check the spatial discretization records in the draft SoRoMoX USD profile."""

from pathlib import Path

import pytest

Sdf = pytest.importorskip("pxr.Sdf")
Usd = pytest.importorskip("pxr.Usd")

_FIXTURES = Path(__file__).parent / "fixtures"


def _stage(name: str, flatten: bool) -> Usd.Stage:
    """Open a composed example or its flattened equivalent.

    Args:
        name: File name in the USD fixture directory.
        flatten: Whether to reopen a flattened layer.

    Returns:
        The stage with all sublayers resolved.
    """
    stage = Usd.Stage.Open(str(_FIXTURES / name))
    return Usd.Stage.Open(stage.Flatten()) if flatten else stage


def _choices(stage: Usd.Stage) -> dict[Sdf.Path, Usd.Prim]:
    """Index each spatial discretization by the path of its rod link.

    Args:
        stage: Composed or flattened robot stage.

    Returns:
        One record per targeted link, independent of relationship order.
    """
    root = stage.GetDefaultPrim()
    links = root.GetRelationship("soromox:links").GetTargets()
    choices = {}
    for path in root.GetRelationship("soromox:spatialDiscretizations").GetTargets():
        record = stage.GetPrimAtPath(path)
        assert record.GetAttribute("soromox:kind").Get() == "spatialDiscretization"
        assert record.GetAttribute("soromox:method").Get() == "GVS"
        (link,) = record.GetRelationship("soromox:link").GetTargets()
        assert link in links and link not in choices
        choices[link] = record
    return choices


def _initial_coordinates(stage: Usd.Stage) -> tuple[float, ...]:
    """Resolve the two-link rod's initial coordinates against its own GVS record.

    Args:
        stage: Two-link rod with a single link initialization record.

    Returns:
        The proximal curvature increments in cell order, in radians per meter.

    Raises:
        ValueError: If the state does not reference its target's spatial discretization.
    """
    root = stage.GetDefaultPrim()
    (path,) = root.GetRelationship("soromox:initialization").GetTargets()
    state = stage.GetPrimAtPath(path)
    assert state.GetAttribute("soromox:kind").Get() == "initialState"
    (link,) = state.GetRelationship("soromox:target").GetTargets()
    assert link == root.GetChild("Proximal").GetPath()
    choice = _choices(stage)[link]
    refs = state.GetRelationship("soromox:spatialDiscretization").GetTargets()
    if refs != [choice.GetPath()]:
        raise ValueError(f"Expected the spatial discretization for {link}")
    return tuple(state.GetAttribute("soromox:q").Get())


@pytest.mark.parametrize("flatten", [False, True])
def test_constant_and_linear_gvs(flatten: bool) -> None:
    """Resolve two links with equal coordinate widths but different bases.

    Args:
        flatten: Whether to check the flattened stage.
    """
    stage = _stage("two-link-rod-constant-linear-gvs.usda", flatten)
    choices = _choices(stage)
    root = stage.GetDefaultPrim()
    proximal = root.GetChild("Proximal").GetPath()
    distal = root.GetChild("Distal").GetPath()
    assert list(choices) == [distal, proximal]
    for link, order, counts, nodes in (
        (proximal, 0, (2, 5, 3), 30),
        (distal, 1, (None, None, None), 5),
    ):
        record = choices[link]
        (path,) = record.GetRelationship("soromox:basis").GetTargets()
        basis = stage.GetPrimAtPath(path)
        assert basis.GetAttribute("soromox:kind").Get() == "legendreBasis"
        assert basis.GetAttribute("soromox:order").Get() == order
        assert list(basis.GetAttribute("soromox:strainComponents").Get()) == ["kappa_z"]
        fields = ("cells", "quadraturePoints", "quadratureIntervals")
        authored = tuple(record.GetAttribute(f"soromox:{key}").Get() for key in fields)
        assert authored == counts
        cells, points, intervals = (
            default if value is None else value
            for value, default in zip(authored, (1, 5, 1), strict=True)
        )
        assert cells * (order + 1) == 2
        assert cells * points * intervals == nodes
    assert _initial_coordinates(stage) == (0.0, 0.0)


@pytest.mark.parametrize("targets", [[], ["DistalGVS"], ["ProximalGVS", "DistalGVS"]])
def test_invalid_initial_binding(targets: list[str]) -> None:
    """Reject missing, foreign or ambiguous spatial discretization references.

    Args:
        targets: Replacement relationship targets on a private copy of the layer.
    """
    stage = _stage("two-link-rod-constant-linear-gvs.usda", flatten=True)
    root = stage.GetDefaultPrim()
    state = root.GetChild("ProximalState")
    state.GetRelationship("soromox:spatialDiscretization").SetTargets(
        [root.GetChild(name).GetPath() for name in targets]
    )
    with pytest.raises(
        ValueError, match="Expected the spatial discretization for .*Proximal"
    ):
        _initial_coordinates(stage)


@pytest.mark.parametrize("flatten", [False, True])
def test_rigid_tendon_driven_rod(flatten: bool) -> None:
    """Distinguish an omitted choice from a rigid stem with the same attachments.

    Args:
        flatten: Whether to check the flattened layers.
    """
    physical = _stage("tendon-driven-rod-with-sensor.usda", flatten)
    rigid = _stage("tendon-driven-rod-rigid.usda", flatten)
    assert _choices(physical) == {}
    choices = _choices(rigid)
    stem_path = rigid.GetDefaultPrim().GetChild("Stem").GetPath()
    assert list(choices) == [stem_path]
    record = choices[stem_path]
    (basis_path,) = record.GetRelationship("soromox:basis").GetTargets()
    basis = rigid.GetPrimAtPath(basis_path)
    assert basis.GetAttribute("soromox:kind").Get() == "emptyBasis"
    assert not record.HasAttribute("soromox:cells")
    assert not basis.HasAttribute("soromox:order")
    assert not basis.HasAttribute("soromox:strainComponents")

    for stage in (physical, rigid):
        root = stage.GetDefaultPrim()
        stem = root.GetChild("Stem")
        mount = root.GetChild("SensorMount")
        assert mount.GetRelationship("soromox:owner").GetTargets() == [stem.GetPath()]
        assert mount.GetAttribute("soromox:abscissa").Get() == 0.075
        tendon = root.GetChild("Flexor")
        span = tendon.GetChild("Span")
        assert span.GetRelationship("soromox:segment").GetTargets() == [stem.GetPath()]
        assert not span.HasRelationship("soromox:spatialDiscretization")
        assert root.GetChild("Pull").GetRelationship(
            "soromox:transmissions"
        ).GetTargets() == [tendon.GetPath()]
