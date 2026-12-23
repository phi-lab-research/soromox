"""Signed gears for scalar joint motions."""

from __future__ import annotations

from dataclasses import dataclass

from ..._validation import _finite
from ...specs import _SCALAR, JointSpec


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
