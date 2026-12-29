"""Signed gears for scalar joint motions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from ..._validation import _as_vector, _finite
from ...specs import _SCALAR, Coordinate, JointSpec


def _scalar_joints(joints: tuple[JointSpec, ...]) -> tuple[JointSpec, ...]:
    """Validate scalar coordinate targets.

    Args:
        joints: Selected joints or members of a compound joint.

    Returns:
        Distinct scalar joints in declaration order.

    Raises:
        ValueError: If the list is empty, repeated or contains nonscalar joints.
    """
    joints = tuple(joints)
    if (
        not joints
        or any(not isinstance(j, JointSpec) or j.kind not in _SCALAR for j in joints)
        or len(set(joints)) != len(joints)
    ):
        raise ValueError("Expected distinct scalar joints")
    return joints


@dataclass(frozen=True, slots=True, eq=False, init=False)
class JointTransmission:
    """Combine scalar joint positions into one affine coordinate.

    Args:
        joint: Scalar target for the single gear form.
        gear: Signed ratio of the single gear.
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

    def __init__(
        self,
        joint: JointSpec | Coordinate | None = None,
        gear: float = 1.0,
        *,
        joints: tuple[JointSpec | Coordinate, ...] = (),
        coefficients: tuple[float, ...] = (),
        bias: float = 0.0,
        coordinate_unit: Literal["rad", "m"] | None = None,
    ) -> None:
        """Normalize a geared motion or affine coordinate into one coefficient row."""
        if joint is not None:
            if joints or coefficients or not gear:
                raise ValueError("Gear requires one motion and a nonzero ratio")
            joints, coefficients = (joint,), (gear,)
        elif gear != 1.0:
            raise ValueError("Specify gear only for one joint")
        resolved = tuple(
            (j.motion or j.owner) if isinstance(j, Coordinate) else j for j in joints
        )
        object.__setattr__(self, "joints", resolved)
        object.__setattr__(self, "coefficients", coefficients)
        object.__setattr__(self, "bias", bias)
        object.__setattr__(self, "coordinate_unit", coordinate_unit)
        self.__post_init__()

    @classmethod
    def affine(
        cls,
        *,
        joints: tuple[JointSpec | Coordinate, ...],
        coefficients: tuple[float, ...],
        bias: float = 0.0,
        coordinate_unit: Literal["rad", "m"] | None = None,
    ) -> JointTransmission:
        """Map multiple motions to one affine displacement.

        Args:
            joints: Ordered motion selectors.
            coefficients: Signed output displacement per unit motion.
            bias: Constant output offset.
            coordinate_unit: Output unit when combining angles and distances.

        Returns:
            One scalar transmission.
        """
        return cls(
            joints=joints,
            coefficients=coefficients,
            bias=bias,
            coordinate_unit=coordinate_unit,
        )

    @property
    def gear(self) -> float:
        """Read the coefficient of a single gear.

        Returns:
            Signed gear ratio.
        """
        if len(self.joints) != 1:
            raise ValueError("A coupled transmission has multiple coefficients")
        return self.coefficients[0]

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
