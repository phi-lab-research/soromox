"""Power-conjugate transmission coordinates and effort units."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from ..cross_sections import _positive_scalar
from ..frames import _as_vector
from ..specs import _SCALAR, JointSpec
from .providers import _finite
from .route import BranchedRoute, Route, Span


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


@dataclass(frozen=True, slots=True, eq=False)
class JointEffort:
    """Map one scalar joint through a signed ideal gear.

    Args:
        joint: Revolute, screw or prismatic joint.
        gear: Nonzero dimensionless gear ratio.

    Raises:
        ValueError: If the joint or gear is invalid.
    """

    joint: JointSpec
    """Scalar target, including an individual compound motion."""
    gear: float = 1.0
    """Signed ratio multiplying joint position and transmitted effort."""

    def __post_init__(self) -> None:
        """Validate the scalar transmission."""
        _scalar_joints((self.joint,))
        gear = _finite(self.gear, "gear")
        if not gear:
            raise ValueError("Gear ratio must be nonzero")
        object.__setattr__(self, "gear", gear)

    @property
    def effort_unit(self) -> str:
        """Identify the unit conjugate to the geared coordinate.

        Returns:
            N for a slide or Nm for a revolute or screw joint.
        """
        return "N" if self.joint.kind == "prismatic" else "Nm"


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
        unit = self.coordinate_unit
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


@dataclass(frozen=True, slots=True, eq=False)
class Tendon:
    """Transmit tension through a directed route with coordinate minus length.

    Args:
        route: One span, serial route or set of lossless branches.
        tension_ref: End at which tension is prescribed or length weighted mean.

    Raises:
        ValueError: If the reference is invalid or attenuation lacks a pulling end.
        TypeError: If the route has an unsupported type.
    """

    route: Span | Route | BranchedRoute
    """Cable geometry, normalized to a serial or branched route."""
    tension_ref: Literal["first", "last", "mean"] = "first"
    """Reference for the positive tension [N]."""

    def __post_init__(self) -> None:
        """Normalize single spans and validate tension conventions."""
        if isinstance(self.route, Span):
            object.__setattr__(self, "route", Route((self.route,)))
        if not isinstance(self.route, Route | BranchedRoute):
            raise TypeError("Expected a tendon route")
        if self.tension_ref not in ("first", "last", "mean"):
            raise ValueError("Unknown tension reference")
        if (
            self.tension_ref == "mean"
            and isinstance(self.route, Route)
            and any(isinstance(e, Span) and e.friction for e in self.route.elements)
        ):
            raise ValueError("Attenuation requires a pulling end")

    @property
    def effort_unit(self) -> str:
        """Identify the tension unit.

        Returns:
            N for tension conjugate to shortening.
        """
        return "N"


@dataclass(frozen=True, slots=True, eq=False)
class Chamber:
    """Use the volume of a constant area chamber as the coordinate.

    Args:
        tendon: Lossless serial geometry supplying positive path length.
        area: Positive effective cross section [m²], applied once to length.

    Raises:
        ValueError: If the geometry or area is invalid.
    """

    tendon: Tendon
    """Unbranched geometry with no losses."""
    area: float
    """Volume change per meter of path length [m²]."""

    def __post_init__(self) -> None:
        """Require a lossless path and a positive area."""
        if (
            not isinstance(self.tendon, Tendon)
            or not isinstance(self.tendon.route, Route)
            or self.tendon.route.has_friction
        ):
            raise ValueError("A chamber requires a lossless serial tendon")
        object.__setattr__(self, "area", _positive_scalar(self.area, "area"))

    @property
    def effort_unit(self) -> str:
        """Identify the pressure unit.

        Returns:
            Pa for pressure conjugate to volume.
        """
        return "Pa"


Transmission = JointEffort | FixedTransmission | Tendon | Chamber
