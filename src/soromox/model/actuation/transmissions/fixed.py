"""Affine transmission coordinates across multiple joints."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from ..._validation import _as_vector, _finite
from ...specs import JointSpec
from .joint import _scalar_joints


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class FixedTransmission:
    """Combine scalar joint positions into one affine coordinate.

    Args:
        joints: Distinct targets in coefficient order.
        coefficients: One multiplier per joint, in output units per input unit.
        bias: Offset in the output coordinate unit.
        coordinate_unit: Output unit, rad or m. Required for mixed input units.

    Raises:
        ValueError: If the mapping, dimensions or coordinate unit are invalid.
    """

    joints: tuple[JointSpec, ...]
    """Motion targets in projection order."""
    coefficients: tuple[float, ...]
    """Signed multipliers in output units per radian or meter."""
    bias: float = 0.0
    """Constant coordinate offset [rad or m]."""
    coordinate_unit: Literal["rad", "m"] | None = None
    """Coordinate unit inferred for homogeneous joints when omitted."""

    def __post_init__(self) -> None:
        """Resolve the scalar coordinate unit and freeze the coefficient row."""
        joints = _scalar_joints(self.joints)
        coeffs = _as_vector(self.coefficients, len(joints), "coefficients")
        if not any(coeffs):
            raise ValueError("Expected a nonzero transmission row")
        units = {"m" if j.kind == "prismatic" else "rad" for j in joints}
        unit: str | None = self.coordinate_unit
        if unit is None and len(units) == 1:
            unit = units.pop()
        if unit not in ("m", "rad"):
            raise ValueError("Declare coordinate_unit as rad or m")
        object.__setattr__(self, "joints", joints)
        object.__setattr__(self, "coefficients", coeffs)
        object.__setattr__(self, "bias", _finite(self.bias, "bias"))
        object.__setattr__(self, "coordinate_unit", unit)

    @property
    def effort_unit(self) -> str:
        """Identify the output effort unit.

        Returns:
            N for displacement or Nm for rotation.
        """
        return "N" if self.coordinate_unit == "m" else "Nm"
