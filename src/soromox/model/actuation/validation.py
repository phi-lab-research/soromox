"""Check physical ownership and prevent repeated load projections."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..frames import Frame
from ..specs import JointSpec, LinkSpec
from .passive import JointImpedance
from .transmissions import FixedTransmission, JointEffort
from .transmissions.routing import ShortestPath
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
    welds: set[frozenset[LinkSpec]],
) -> None:
    """Check all attachments against the physical tree.

    Args:
        route: Serial portion of the transmission.
        owners: Links and joints that can own frames.
        welds: Direct fixed connections, traversable in either direction.

    Raises:
        ValueError: If a frame or lumen is foreign or a channel crosses a
            moving joint without a guide.
    """
    frames: list[Frame] = []
    for element in route.elements:
        if isinstance(element, Span):
            frames.extend((element.start, element.end))
            if isinstance(element.routing, ShortestPath) and element.routing.constraint:
                links = element.routing.constraint.links
                if not owners.issuperset(links):
                    raise ValueError("Constraint links must belong to this model")
                if any(
                    frozenset(pair) not in welds
                    for pair in zip(links[:-1], links[1:], strict=True)
                ):
                    raise ValueError(
                        "A constrained span needs ordered welds or explicit crossing guides"
                    )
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
        if isinstance(element, JointImpedance):
            if not joints.issuperset(element.joints):
                raise ValueError("Impedance joint is outside this model")
            for i, joint in enumerate(element.joints):
                for key in ("stiffness", "damping"):
                    if getattr(joint, key) and getattr(element, key)[i][i]:
                        raise ValueError(f"Duplicate {key} on joint {joint.name!r}")
        else:
            targets.append(element.transmission)
    if len(set(targets)) != len(targets):
        raise ValueError("A transmission cannot carry duplicate loads")
    welds = {
        frozenset((edge.parent.owner, edge.child))
        for edge in spec.connections
        if edge.joint.kind == "fixed" and isinstance(edge.parent.owner, LinkSpec)
    }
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
                    _validate_route(branch.route, owners, welds)
            else:
                assert isinstance(
                    route, Route
                )  # Single spans normalize at construction.
                _validate_route(route, owners, welds)
