"""Check the spatial discretization records in the draft SoRoMoX USD profile."""

from pathlib import Path

import pytest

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


def _choices(stage: Usd.Stage) -> dict[str, Usd.Prim]:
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
        assert link in links and str(link) not in choices
        choices[str(link)] = record
    return choices


def _initial_coordinates(stage: Usd.Stage) -> tuple[float, ...]:
    """Resolve the mixed rod's initial coordinates against its own GVS record.

    Args:
        stage: Mixed rod with a single link initialization record.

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
    assert str(link) == "/Arm/Proximal"
    choice = _choices(stage)[str(link)]
    refs = state.GetRelationship("soromox:spatialDiscretization").GetTargets()
    if refs != [choice.GetPath()]:
        raise ValueError(f"Expected the spatial discretization for {link}")
    return tuple(state.GetAttribute("soromox:q").Get())


@pytest.mark.parametrize("flatten", [False, True])
def test_mixed_spatial_discretization(flatten: bool) -> None:
    """Resolve two links with equal coordinate widths but different bases.

    Args:
        flatten: Whether to check the flattened stage.
    """
    stage = _stage("mixed-discretization.usda", flatten)
    choices = _choices(stage)
    assert list(choices) == ["/Arm/Distal", "/Arm/Proximal"]
    for link, order, counts, nodes in (
        ("/Arm/Proximal", 0, (2, 5, 3), 30),
        ("/Arm/Distal", 1, (None, None, None), 5),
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


@pytest.mark.parametrize(
    "targets", [[], ["/Arm/DistalGVS"], ["/Arm/ProximalGVS", "/Arm/DistalGVS"]]
)
def test_invalid_initial_binding(targets: list[str]) -> None:
    """Reject missing, foreign or ambiguous spatial discretization references.

    Args:
        targets: Replacement relationship targets on a private copy of the layer.
    """
    stage = _stage("mixed-discretization.usda", flatten=True)
    state = stage.GetPrimAtPath("/Arm/ProximalState")
    state.GetRelationship("soromox:spatialDiscretization").SetTargets(targets)
    with pytest.raises(ValueError, match="/Arm/Proximal"):
        _initial_coordinates(stage)


@pytest.mark.parametrize("flatten", [False, True])
def test_rigid_flexor_spatial_discretization(flatten: bool) -> None:
    """Distinguish an omitted choice from a rigid stem with the same attachments.

    Args:
        flatten: Whether to check the flattened layers.
    """
    physical = _stage("interior-inertia.usda", flatten)
    rigid = _stage("rigid-rod.usda", flatten)
    assert _choices(physical) == {}
    choices = _choices(rigid)
    assert list(choices) == ["/Arm/Stem"]
    record = choices["/Arm/Stem"]
    (basis_path,) = record.GetRelationship("soromox:basis").GetTargets()
    basis = rigid.GetPrimAtPath(basis_path)
    assert basis.GetAttribute("soromox:kind").Get() == "emptyBasis"
    assert not record.HasAttribute("soromox:cells")
    assert not basis.HasAttribute("soromox:order")
    assert not basis.HasAttribute("soromox:strainComponents")

    for stage in (physical, rigid):
        stem = stage.GetPrimAtPath("/Arm/Stem")
        mount = stage.GetPrimAtPath("/Arm/SensorMount")
        assert mount.GetRelationship("soromox:owner").GetTargets() == [stem.GetPath()]
        assert mount.GetAttribute("soromox:abscissa").Get() == 0.075
        span = stage.GetPrimAtPath("/Arm/Flexor/Span")
        assert span.GetRelationship("soromox:segment").GetTargets() == [stem.GetPath()]
        assert not span.HasRelationship("soromox:spatialDiscretization")
        assert stage.GetPrimAtPath("/Arm/Pull").GetRelationship(
            "soromox:transmission"
        ).GetTargets() == [stage.GetPrimAtPath("/Arm/Flexor").GetPath()]
