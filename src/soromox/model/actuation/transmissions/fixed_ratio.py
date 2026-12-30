"""Fixed ratios for joint motions and strain coefficients."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from ..._validation import _as_vector, _finite
from ...specs import Coordinate, JointSpec


@dataclass(frozen=True, slots=True, eq=False, init=False)
class FixedRatioTransmission:
    """Map joint motions and strain coefficients to one angle or displacement.

    The output is ``offset + sum(coefficient * coordinate)``. For a single
    coordinate, ``gear`` is its signed coefficient.

    Use ``joint.coordinate()`` for a scalar joint, ``joint.coordinate(motion=...)``
    for a compound motion or ``link.strain_coordinate(component=...)`` for a
    strain coefficient.
    The offset affects only position. Rate and effort use the signed ratios.

    Args:
        coordinate: Scalar selector for a single gear.
        gear: Signed ratio in output units per unit of the selected coordinate.
        coordinates: Distinct selectors for a weighted sum, in coefficient order.
        coefficients: Signed output displacement per unit of each input.
        offset: Constant offset in output units.
        coordinate_unit: Output unit, rad or m. Required for strain or mixed units.

    Raises:
        ValueError: If the selectors, coefficients or output unit are invalid.
    """

    coordinates: tuple[Coordinate, ...]
    """Ordered joint motion or strain coefficient selectors."""
    coefficients: tuple[float, ...]
    """Signed multipliers in output units per input unit."""
    offset: float = 0.0
    """Constant coordinate offset [rad or m]."""
    coordinate_unit: Literal["rad", "m"]
    """Angle or displacement unit of the transmission output."""

    def __init__(
        self,
        coordinate: Coordinate | None = None,
        gear: float = 1.0,
        *,
        coordinates: tuple[Coordinate, ...] = (),
        coefficients: tuple[float, ...] = (),
        offset: float = 0.0,
        coordinate_unit: Literal["rad", "m"] | None = None,
    ) -> None:
        """Normalize a single gear or a weighted sum to one coefficient row."""
        if coordinate is not None:
            if coordinates or coefficients or not gear:
                raise ValueError("Gear requires one coordinate and a nonzero ratio")
            coordinates, coefficients = (coordinate,), (gear,)
        elif gear != 1.0:
            raise ValueError("Specify gear only for one coordinate")
        coordinates = tuple(coordinates)
        if (
            not coordinates
            or any(not isinstance(item, Coordinate) for item in coordinates)
            or len(set(coordinates)) != len(coordinates)
        ):
            raise ValueError("Expected distinct scalar coordinates")
        coefficients = _as_vector(coefficients, len(coordinates), "coefficients")
        if not any(coefficients):
            raise ValueError("Expected a nonzero transmission row")
        if coordinate_unit is None:
            # A strain coefficient's units depend on the basis chosen at build.
            units = set()
            for item in coordinates:
                if not isinstance(item.owner, JointSpec):
                    raise ValueError("Declare coordinate_unit for strain coefficients")
                motion = item.motion or item.owner
                units.add("m" if motion.kind == "prismatic" else "rad")
            if len(units) == 1:
                coordinate_unit = units.pop()
        if coordinate_unit not in ("m", "rad"):
            raise ValueError("Declare coordinate_unit as rad or m")
        object.__setattr__(self, "coordinates", coordinates)
        object.__setattr__(self, "coefficients", coefficients)
        object.__setattr__(self, "offset", _finite(offset, "offset"))
        object.__setattr__(self, "coordinate_unit", coordinate_unit)

    @property
    def gear(self) -> float:
        """Read the coefficient of a single gear.

        Returns:
            Signed gear ratio.
        """
        if len(self.coordinates) != 1:
            raise ValueError("A coupled transmission has multiple coefficients")
        return self.coefficients[0]

    @property
    def effort_unit(self) -> str:
        """Identify the output effort unit.

        Returns:
            N for displacement or Nm for rotation.
        """
        return "N" if self.coordinate_unit == "m" else "Nm"
