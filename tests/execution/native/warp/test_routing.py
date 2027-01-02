"""Constrained routing dispatch."""

from tests.execution.channel_cases import check_constrained_route_requires_solver


def test_constrained_route_requires_solver() -> None:
    """Reject constrained queries before evaluating a chord."""
    check_constrained_route_requires_solver("warp")
