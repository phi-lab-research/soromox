"""Tendons, pushrods and pressure chambers along a material or spatial route."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import KW_ONLY, dataclass
from typing import Literal

from ..._validation import _positive_scalar
from .routing.route import BranchedRoute, Guide, Route, Span


def _lossless_route(route: Span | Route | BranchedRoute) -> Route:
    """Normalize a chamber or pushrod to its axial geometry.

    Args:
        route: Path through the rod.

    Returns:
        A serial sequence of spans and guides.

    Raises:
        ValueError: If the path requires a tension split, friction or winding.
    """
    if isinstance(route, Span):
        route = Route((route,))
    if (
        not isinstance(route, Route)
        or route.has_friction
        or any(not isinstance(element, (Span, Guide)) for element in route.elements)
    ):
        raise ValueError("Expected a lossless serial route of spans and guides")
    return route


@dataclass(frozen=True, slots=True, eq=False)
class ThreadlikeTransmission(ABC):
    """Relate a routed length to the coordinate on which an effort acts.

    Args:
        route: Geometry traversed from entrance to exit. A single span is
            normalized to a serial route during construction.
    """

    route: Span | Route | BranchedRoute
    """Ordered geometry used to compute length and its rate."""

    @property
    @abstractmethod
    def coordinate_scale(self) -> float:
        """Convert a length increment into a coordinate increment.

        Returns:
            Signed length factor or effective chamber area [m²].
        """

    @property
    def effort_unit(self) -> str:
        """Identify the unit of the effort conjugate to the coordinate.

        Returns:
            N for axial force or Pa for pressure.
        """
        return "N"


@dataclass(frozen=True, slots=True, eq=False)
class Tendon(ThreadlikeTransmission):
    """Apply a nonnegative tension along a route.

    Args:
        route: One span, a serial route or a set of lossless branches.
        tension_ref: Pulling end or length weighted mean tension.

    Raises:
        ValueError: If the reference is invalid or attenuation lacks a pulling end.
        TypeError: If the route has an unsupported type.
    """

    _: KW_ONLY
    tension_ref: Literal["first", "last", "mean"] = "first"
    """Location at which positive tension is specified."""

    def __post_init__(self) -> None:
        """Normalize the route and check the tension reference."""
        if isinstance(self.route, Span):
            object.__setattr__(self, "route", Route((self.route,)))
        if not isinstance(self.route, Route | BranchedRoute):
            raise TypeError("Expected a span, route or branched route")
        if self.tension_ref not in ("first", "last", "mean"):
            raise ValueError("Unknown tension reference")
        if (
            self.tension_ref == "mean"
            and isinstance(self.route, Route)
            and any(isinstance(e, Span) and e.friction for e in self.route.elements)
        ):
            raise ValueError("Attenuation requires a pulling end")

    @property
    def coordinate_scale(self) -> float:
        """Convert extension to shortening.

        Returns:
            Minus one because positive tension shortens the route.
        """
        return -1.0


@dataclass(frozen=True, slots=True, eq=False)
class Pushrod(ThreadlikeTransmission):
    """Apply a nonnegative compressive force along a lossless route.

    Args:
        route: A span or serial route of spans and point guides.

    Raises:
        ValueError: If the route contains losses, branches or winding hardware.
    """

    route: Span | Route
    """Serial geometry between the pushing and receiving ends."""

    def __post_init__(self) -> None:
        """Check the pushrod geometry."""
        object.__setattr__(self, "route", _lossless_route(self.route))

    @property
    def coordinate_scale(self) -> float:
        """Measure extension along the route.

        Returns:
            Plus one because positive compression extends the route.
        """
        return 1.0


@dataclass(frozen=True, slots=True, eq=False)
class Chamber(ThreadlikeTransmission):
    """Use the volume of a constant area chamber as the coordinate.

    Args:
        route: Lossless span or serial route of spans and point guides.
        area: Positive effective cross section [m²], applied once to length.

    Raises:
        ValueError: If the geometry or area is invalid.
    """

    route: Span | Route
    """Unbranched geometry with no losses."""
    _: KW_ONLY
    area: float
    """Volume change per meter of path length [m²]."""

    def __post_init__(self) -> None:
        """Require a lossless path and a positive area."""
        object.__setattr__(self, "route", _lossless_route(self.route))
        object.__setattr__(self, "area", _positive_scalar(self.area, "area"))

    @property
    def effort_unit(self) -> str:
        """Identify the pressure unit.

        Returns:
            Pa for pressure conjugate to volume.
        """
        return "Pa"

    @property
    def coordinate_scale(self) -> float:
        """Convert extension to volume change.

        Returns:
            Effective area [m²] multiplying the route length increment.
        """
        return self.area
