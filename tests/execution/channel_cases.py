"""Constrained routing dispatch."""

import pytest

from soromox import UnsupportedQueryError
from soromox import model as routed


def check_constrained_route_requires_solver(backend: str) -> None:
    """Reject constrained queries before evaluating a chord.

    Args:
        backend: Backend under test.
    """
    rod = routed.LinkSpec(
        "rod",
        length=0.1,
        density=1000,
        cross_section=routed.CrossSection.circular(radius=0.01),
        material=routed.IsotropicMaterial(1e6, 0.3),
    )
    channel = routed.routing.Channel(routed.CrossSection.circular(radius=0.002))
    span = routed.Span(
        rod.base, rod.tip, routing=routed.routing.ShortestPath(constraint=channel)
    )
    drive = routed.ActuatorSpec(
        "cable", transmission=routed.Tendon(span), model=routed.DirectEffort()
    )
    model = (
        routed.ModelSpec(rod)
        .with_actuators(drive)
        .build(spatial_discretization=routed.GVS.legendre(order=0))
    )
    run = model.prepare(backend=backend, device="cpu")
    with pytest.raises(UnsupportedQueryError, match="channel solver"):
        run.query("actuation_matrix")
    p = run.parameters()
    with pytest.raises(UnsupportedQueryError, match="channel solver"):
        run.route_geometry(p, run.state(p), span)
