"""Bilateral conditions outside the primary kinematic tree."""

from dataclasses import dataclass, field
from math import isfinite
from typing import Literal

from .frames import Frame
from .specs import Coordinate


@dataclass(frozen=True, slots=True)
class Closure:
    """Constrain two frames without adding another primary connection.

    Args:
        name: Constraint name for diagnostics.
        first: First attachment frame.
        second: Second attachment frame.
        kind: A point closure matches origins. A weld also matches orientations.

    Raises:
        TypeError: If an endpoint is not a frame.
        ValueError: If the kind is unknown, the frames coincide by definition
            or either endpoint includes a sample axis.
    """

    name: str
    """Constraint name."""
    first: Frame
    """First endpoint of the loop."""
    second: Frame
    """Second endpoint of the loop."""
    kind: Literal["point", "weld"]
    """Components of the relative pose to constrain."""

    def __post_init__(self) -> None:
        """Check the closure kind and both endpoint bindings."""
        if self.kind not in ("point", "weld"):
            raise ValueError("A closure must be point or weld")
        for endpoint in (self.first, self.second):
            if not isinstance(endpoint, Frame):
                raise TypeError("A closure requires two frames")
            endpoint._validate_attachment()
        if self.first == self.second:
            raise ValueError("A closure needs two distinct frames")


@dataclass(frozen=True, slots=True, eq=False)
class CoordinateConstraint:
    """Constrain a scalar joint motion or strain coefficient to equal a target.

    Args:
        name: Unique label within the mechanism.
        coordinate: Joint member or strain selector.
        target: Constant value in the coordinate's physical units.
        relation: Use ``"equal"`` to enforce coordinate = target.
    """

    name: str
    coordinate: Coordinate
    target: float
    relation: Literal["equal"] = field(kw_only=True)

    def __post_init__(self) -> None:
        """Validate the selector and target before binding."""
        if self.relation != "equal":
            raise ValueError("Expected an equality constraint")
        if not isinstance(self.coordinate, Coordinate) or not isfinite(self.target):
            raise ValueError("Expected a scalar coordinate and finite target")
