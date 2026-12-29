"""Frame closures, coordinate constraints and frictionless contacts."""

from dataclasses import dataclass, field
from math import hypot, isfinite
from typing import Literal

from .actuation.actuators import ActuatorSpec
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
    """Prescribe or bound one scalar motion or strain coefficient.

    Args:
        name: Unique label within the mechanism.
        coordinate: Joint member or strain selector.
        target: Constant value in the coordinate's physical units.
        relation: Equality, lower bound or upper bound.
    """

    name: str
    coordinate: Coordinate
    target: float
    relation: Literal["equal", "lower", "upper"] = field(kw_only=True)

    def __post_init__(self) -> None:
        """Validate the selector and target before binding."""
        if self.relation not in ("equal", "lower", "upper"):
            raise ValueError("Invalid constraint relation")
        if not isinstance(self.coordinate, Coordinate) or not isfinite(self.target):
            raise ValueError("Expected a scalar coordinate and finite target")


@dataclass(frozen=True, slots=True, eq=False)
class TransmissionConstraint:
    """Prescribe or bound a signed transmission displacement.

    Args:
        name: Unique label.
        actuator: Owner of the transmission.
        target: Signed displacement or volume. A tendon uses negative length.
        channel: Local index in the actuator's effort order.
        relation: Equality, lower bound or upper bound.
    """

    name: str
    actuator: ActuatorSpec
    target: float
    channel: int = 0
    relation: Literal["equal", "lower", "upper"] = field(kw_only=True)

    def __post_init__(self) -> None:
        """Check the channel and target declaration."""
        if self.relation not in ("equal", "lower", "upper") or not isfinite(
            self.target
        ):
            raise ValueError("Invalid transmission target")
        if (
            not isinstance(self.channel, int)
            or not 0 <= self.channel < self.actuator.num_efforts
        ):
            raise ValueError("Invalid effort channel")


@dataclass(frozen=True, slots=True, eq=False)
class ContactConstraint:
    """Supply frictionless contact between a material point and a world plane.

    Args:
        name: Unique label.
        frame: Point on the mechanism.
        normal: World direction toward free space, normalized on construction.
        offset: Signed distance from the world origin at time zero in metres.
        normal_speed: Constant speed along the normalized normal in m/s.
    """

    name: str
    frame: Frame
    normal: tuple[float, float, float]
    offset: float = 0.0
    normal_speed: float = 0.0
    relation = "lower"

    def __post_init__(self) -> None:
        """Validate the attachment and normalize the plane normal."""
        self.frame._validate_attachment()
        magnitude = hypot(*self.normal)
        if (
            len(self.normal) != 3
            or magnitude == 0
            or not isfinite(magnitude)
            or not isfinite(self.offset)
            or not isfinite(self.normal_speed)
        ):
            raise ValueError("Expected a finite plane and nonzero normal")
        object.__setattr__(self, "normal", tuple(x / magnitude for x in self.normal))


Constraint = CoordinateConstraint | TransmissionConstraint | ContactConstraint
