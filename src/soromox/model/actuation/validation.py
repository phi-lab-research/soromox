"""Check physical ownership and prevent repeated load projections."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..frames import Frame
from ..specs import JointSpec, LinkSpec, StrainCoordinate
from .passive import CoordinateImpedance
from .transmissions import FixedTransmission, JointEffort
from .transmissions.routing.route import (
    BranchedRoute,
    CylinderWrap,
    Guide,
    Route,
    Span,
    Spool,
)

if TYPE_CHECKING:
    from ..graph import ModelSpec


def _validate_route(
    route: Route,
    owners: set[LinkSpec | JointSpec],
) -> None:
    """Check all attachments against the physical tree.

    Args:
        route: Serial portion of the transmission.
        owners: Links and joints that can own frames.

    Raises:
        ValueError: If a frame belongs to another model.
    """
    frames: list[Frame] = []
    for element in route.elements:
        if isinstance(element, Span):
            frames.extend((element.start, element.end))
        elif isinstance(element, Guide):
            frames.append(element.frame)
        elif isinstance(element, CylinderWrap):
            frames.append(element.cylinder.frame)
            if element.side is not None:
                frames.append(element.side)
        elif isinstance(element, Spool):
            frames.extend((element.cylinder.frame, element.anchor))
    if any(frame.owner is not None and frame.owner not in owners for frame in frames):
        raise ValueError("Route frame owner is outside this model")


def validate_loads(
    spec: ModelSpec, owners: set[LinkSpec | JointSpec], joints: set[JointSpec]
) -> None:
    """Check each active and passive physical load once.

    Args:
        spec: Physical graph with frozen actuator and passive sequences.
        owners: Physical frame owners, excluding individual compound motions.
        joints: Owned joints including scalar motions in compound joints.

    Raises:
        ValueError: If a load repeats, a target is foreign or a spring or
            tension boundary is specified more than once.
    """
    if len(set(spec.actuators)) != len(spec.actuators) or len(
        set(spec.passive_elements)
    ) != len(spec.passive_elements):
        raise ValueError("A load may occur only once")
    targets = [t for drive in spec.actuators for t in drive.transmissions]
    for element in spec.passive_elements:
        if isinstance(element, CoordinateImpedance):
            for i, target in enumerate(element.coordinates):
                if isinstance(target, StrainCoordinate):
                    if target.link not in owners:
                        raise ValueError("Impedance link is outside this model")
                    continue
                joint = target
                if joint not in joints:
                    raise ValueError("Impedance joint is outside this model")
                for key in ("stiffness", "damping"):
                    if getattr(joint, key) and getattr(element, key)[i][i]:
                        raise ValueError(f"Duplicate {key} on joint {joint.name!r}")
        else:
            targets.append(element.transmission)
    if len(set(targets)) != len(targets):
        raise ValueError("A transmission cannot carry duplicate loads")
    for target in targets:
        if isinstance(target, JointEffort | FixedTransmission):
            selected = (
                (target.joint,) if isinstance(target, JointEffort) else target.joints
            )
            if not joints.issuperset(selected):
                raise ValueError("Transmission joint is outside this model")
        else:
            route = target.route
            if isinstance(route, BranchedRoute):
                for branch in route.branches:
                    _validate_route(branch.route, owners)
            else:
                assert isinstance(
                    route, Route
                )  # Single spans normalize at construction.
                _validate_route(route, owners)
