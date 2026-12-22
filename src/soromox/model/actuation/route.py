"""Directed transmission routes, guide hardware and friction declarations."""

from __future__ import annotations

from dataclasses import KW_ONLY, dataclass
from math import hypot

import numpy as np

from ..cross_sections import _positive_scalar
from ..frames import Frame, FrameBinding
from ..specs import JointSpec, LinkSpec
from .custom_implementations import _finite
from .routing import CustomProfile, Lumen, PrescribedPath, ShortestPath


def _validate_attachment_frame(frame: Frame) -> None:
    """Check a point attachment.

    Args:
        frame: Frame locating the attachment.

    Raises:
        ValueError: If the point is missing or has a sample axis.
    """
    if not isinstance(frame, Frame):
        raise ValueError("A route needs a frame at each attachment")
    frame._validate_attachment()


def _resolve_material_abscissa(frame: Frame) -> np.ndarray:
    """Resolve a material abscissa in every supplied world.

    Args:
        frame: Attachment on a rod.

    Returns:
        A scalar or vector of reference distances [m].

    Raises:
        ValueError: If the frame has no material abscissa or an axial offset.
    """
    link = frame.owner
    if (
        not isinstance(link, LinkSpec)
        or link.length is None
        or frame.local_transform.xyz[0] != 0
    ):
        raise ValueError("Expected a transverse point on a rod")
    if frame.binding is FrameBinding.BASE:
        return np.asarray(0.0)
    if frame.binding is FrameBinding.TIP:
        return np.asarray(link.length)
    if frame.binding is FrameBinding.ABSCISSA:
        return np.asarray(frame.coordinate)
    if frame.binding is FrameBinding.FRACTION:
        return np.asarray(frame.coordinate) * link.length
    raise ValueError("Expected a material abscissa")


@dataclass(frozen=True, slots=True)
class Capstan:
    """Declare static and sliding friction at a discrete bend.

    Args:
        mu_static: Nonnegative static coefficient.
        mu_kinetic: Sliding coefficient between zero and the static value.

    Raises:
        ValueError: If the friction coefficients are invalid.
    """

    mu_static: float
    """Dimensionless sticking coefficient."""
    mu_kinetic: float
    """Dimensionless sliding coefficient."""

    def __post_init__(self) -> None:
        """Check the ordering of the friction coefficients."""
        for key in ("mu_static", "mu_kinetic"):
            object.__setattr__(self, key, _finite(getattr(self, key), key, minimum=0))
        if self.mu_kinetic > self.mu_static:
            raise ValueError("Kinetic friction cannot exceed static friction")


@dataclass(frozen=True, slots=True)
class Attenuation:
    """Describe distributed tension loss for a specified pulling direction.

    Args:
        mu: Nonnegative dimensionless sliding coefficient.

    Raises:
        ValueError: If the coefficient is invalid.
    """

    mu: float
    """Exponent coefficient per radian of accumulated turning."""

    def __post_init__(self) -> None:
        """Check the loss coefficient."""
        object.__setattr__(self, "mu", _finite(self.mu, "mu", minimum=0))


@dataclass(frozen=True, slots=True)
class Span:
    """Connect two ordered points with a routing model.

    Args:
        start: Entrance frame.
        end: Exit frame.
        routing: Prescribed material path or shortest path. Defaults to a chord.
        friction: Optional distributed sliding loss on an embedded span.

    Raises:
        ValueError: If frames, geometry or routing constraints disagree.
        TypeError: If the routing or loss description is invalid.
    """

    start: Frame
    """Entrance in the direction of traversal."""
    end: Frame
    """Exit in the direction of traversal."""
    _: KW_ONLY
    routing: PrescribedPath | ShortestPath = ShortestPath()
    """Path between the two attachments."""
    friction: Attenuation | None = None
    """Optional continuum attenuation, distinct from static bend friction."""

    def __post_init__(self) -> None:
        """Check both endpoint positions in every declared world."""
        _validate_attachment_frame(self.start)
        _validate_attachment_frame(self.end)
        start, end = self.start.coordinate, self.end.coordinate
        if (
            isinstance(start, tuple)
            and isinstance(end, tuple)
            and len(start) != len(end)
            and min(len(start), len(end)) != 1
        ):
            raise ValueError("Span endpoints have incompatible world counts")
        if self.friction is not None and not isinstance(self.friction, Attenuation):
            raise TypeError("A span accepts only distributed attenuation")
        path = self.routing
        if isinstance(path, PrescribedPath):
            if self.start.owner is not self.end.owner:
                raise ValueError("A prescribed profile must stay on one rod")
            length = np.abs(
                _resolve_material_abscissa(self.end)
                - _resolve_material_abscissa(self.start)
            )
            if np.any(length == 0):
                raise ValueError("A prescribed span needs nonzero reference length")
            offsets = (
                self.start.local_transform.xyz[1:],
                self.end.local_transform.xyz[1:],
            )
            for distance in np.unique(length):
                if not np.allclose(
                    path._endpoints(float(distance)), offsets, rtol=1e-10, atol=1e-12
                ):
                    raise ValueError("Profile endpoints disagree with the span frames")
            if (
                self.friction
                and isinstance(path.profile, CustomProfile)
                and path.profile.derivative_order < 2
            ):
                raise ValueError("Attenuation requires second spatial derivatives")
        elif isinstance(path, ShortestPath):
            constraint = path.constraint
            if constraint is None:
                if self.friction:
                    raise ValueError(
                        "An unconstrained chord has no distributed contact"
                    )
                return
            for frame, i in ((self.start, 0), (self.end, -1)):
                s = _resolve_material_abscissa(frame)
                if frame.owner is not constraint.links[i]:
                    raise ValueError(
                        "Endpoint must belong to the corresponding constraint link"
                    )
                if isinstance(constraint, Lumen) and not constraint._contains(
                    i, s, frame.local_transform.xyz[1:]
                ):
                    raise ValueError("Endpoint must lie inside the corresponding lumen")
        else:
            raise TypeError("Expected PrescribedPath or ShortestPath")


@dataclass(frozen=True, slots=True)
class Guide:
    """Locate a sliding cable guide.

    Args:
        frame: Point traversed by the cable.
        friction: Optional discrete bend friction at an interior guide.

    Raises:
        ValueError: If the point is invalid.
        TypeError: If the friction is not a bend law.
    """

    frame: Frame
    """Guide point."""
    friction: Capstan | None = None
    """Bend law, absent for a lossless guide."""

    def __post_init__(self) -> None:
        """Validate the guide attachment and optional bend."""
        _validate_attachment_frame(self.frame)
        if self.friction is not None and not isinstance(self.friction, Capstan):
            raise TypeError("Guide friction requires a Capstan")


@dataclass(frozen=True, slots=True)
class Cylinder:
    """Describe a cylindrical contact surface.

    Args:
        frame: Cylinder center with local +z along the axis.
        radius: Positive radius [m].

    Raises:
        ValueError: If the attachment or radius is invalid.
    """

    frame: Frame
    """Center and orientation of the cylinder."""
    radius: float
    """Contact radius [m]."""

    def __post_init__(self) -> None:
        """Check the surface geometry."""
        _validate_attachment_frame(self.frame)
        object.__setattr__(self, "radius", _positive_scalar(self.radius, "radius"))


@dataclass(frozen=True, slots=True, kw_only=True)
class CylinderWrap:
    """Route over an idler with optional bend friction.

    Args:
        cylinder: Contact geometry.
        side: Optional point selecting the tangent side.
        winding: Signed direction about the cylinder axis, +1 or −1.
        detachable: Whether the cable may leave the idler.
        friction: Optional bend law. Omit for lossless contact.

    Raises:
        TypeError: If the cylinder or friction type is invalid.
        ValueError: If the side or winding is invalid.
    """

    cylinder: Cylinder
    """Idler geometry."""
    side: Frame | None = None
    """Optional tangent selection point."""
    winding: int = 1
    """Positive or negative traversal about local +z."""
    detachable: bool = True
    """Whether lift-off is permitted."""
    friction: Capstan | None = None
    """Optional discrete bend friction."""

    def __post_init__(self) -> None:
        """Validate contact geometry and friction independently."""
        if not isinstance(self.cylinder, Cylinder):
            raise TypeError("Expected a cylinder")
        if self.side is not None:
            _validate_attachment_frame(self.side)
        if type(self.winding) is not int or self.winding not in (-1, 1):
            raise ValueError("Wrap winding must be +1 or -1")
        if not isinstance(self.detachable, bool):
            raise TypeError("detachable must be boolean")
        if self.friction is not None and not isinstance(self.friction, Capstan):
            raise TypeError("Wrap friction requires a Capstan")


@dataclass(frozen=True, slots=True, kw_only=True)
class Spool:
    """Wind cable from an off-axis anchor on a revolute drum.

    Args:
        hinge: Revolute shaft joint.
        cylinder: Drum mounted on the shaft's child anchor.
        anchor: Cable attachment on the same rotating frame.
        turns: Signed winding in turns at the reference configuration.

    Raises:
        ValueError: If the shaft, anchor, drum alignment or winding is invalid.
    """

    hinge: JointSpec
    """Shaft about which the drum winds."""
    cylinder: Cylinder
    """Drum surface."""
    anchor: Frame
    """Material endpoint fixed to the rotating drum."""
    turns: float
    """Signed initial number of revolutions."""

    def __post_init__(self) -> None:
        """Check the drum and anchor in the rotating joint frame."""
        if not isinstance(self.hinge, JointSpec) or self.hinge.kind != "revolute":
            raise ValueError("Spool requires a revolute hinge")
        if not isinstance(self.cylinder, Cylinder):
            raise TypeError("Expected a cylinder")
        _validate_attachment_frame(self.anchor)
        for frame in (self.cylinder.frame, self.anchor):
            if (
                frame.owner is not self.hinge
                or frame.binding is not FrameBinding.CHILD_ANCHOR
            ):
                raise ValueError("Drum and anchor must be on the rotating child anchor")
        assert self.hinge.axis is not None
        center = self.cylinder.frame.local_transform
        axis = np.array(center.rotation)[:, 2]
        if not np.allclose(
            np.cross(axis, self.hinge.axis), 0, atol=1e-12
        ) or not np.allclose(np.cross(axis, center.xyz), 0, atol=1e-12):
            raise ValueError("Drum and shaft axes must coincide")
        local = center.inverse() @ self.anchor.local_transform
        if not hypot(*local.xyz[:2]):
            raise ValueError("Spool anchor must be off axis")
        object.__setattr__(self, "turns", _finite(self.turns, "turns"))


_Element = Span | Guide | CylinderWrap | Spool


@dataclass(frozen=True, slots=True)
class Route:
    """Order the spans and hardware of one transmission.

    Args:
        elements: Connected spans, point guides, wraps and an optional first
            spool. Adjacent guides imply a chord. Include explicit spans
            between distinct fixed points on either side of a crossing.

    Raises:
        ValueError: If the route is incomplete or disconnected.
        TypeError: If an element is unsupported.
    """

    elements: tuple[_Element, ...]
    """Route elements in material traversal order."""

    def __post_init__(self) -> None:
        """Require complete endpoint and contact declarations."""
        items = tuple(self.elements)
        if not items or (len(items) == 1 and not isinstance(items[0], Span)):
            raise ValueError("A route needs two endpoints")
        for i, item in enumerate(items):
            if not isinstance(item, _Element):
                raise TypeError("Unsupported route element")
            if isinstance(item, Spool) and i:
                raise ValueError("A spool must start the route")
            if i in (0, len(items) - 1) and (
                isinstance(item, CylinderWrap)
                or (isinstance(item, Guide) and item.friction)
            ):
                raise ValueError("A bend requires endpoints on both sides")
            if i:
                previous = items[i - 1]
                if isinstance(previous, Span) and isinstance(item, Span | Guide):
                    entrance = item.start if isinstance(item, Span) else item.frame
                    if previous.end != entrance:
                        raise ValueError("Disconnected span exit requires a crossing")
                if (
                    isinstance(previous, Guide)
                    and isinstance(item, Span)
                    and previous.frame != item.start
                ):
                    raise ValueError("Disconnected guide and span entrance")
        object.__setattr__(self, "elements", items)

    @property
    def has_friction(self) -> bool:
        """Check whether the route includes any friction declaration.

        Returns:
            True for a discrete bend law or distributed attenuation.
        """
        return any(
            e.friction is not None for e in self.elements if not isinstance(e, Spool)
        )


@dataclass(frozen=True, slots=True)
class Branch:
    """Scale one lossless route by an ideal pulley divisor.

    Args:
        route: Serial lossless route.
        divisor: Positive divisor for both length and rate.

    Raises:
        ValueError: If the route is frictional or the divisor is invalid.
    """

    route: Route
    """Serial route before scaling."""
    divisor: float = 1.0
    """Dimensionless pulley divisor."""

    def __post_init__(self) -> None:
        """Exclude frictional splits and invalid ratios."""
        if not isinstance(self.route, Route) or self.route.has_friction:
            raise ValueError("A branch requires a lossless route")
        object.__setattr__(self, "divisor", _positive_scalar(self.divisor, "divisor"))


@dataclass(frozen=True, slots=True)
class BranchedRoute:
    """Combine lossless routes into one transmission coordinate.

    Args:
        branches: At least two routes with their pulley divisors.

    Raises:
        ValueError: If fewer than two distinct branches are supplied.
    """

    branches: tuple[Branch, ...]
    """Ordered branch contributions."""

    def __post_init__(self) -> None:
        """Freeze the ordered pulley branches."""
        branches = tuple(self.branches)
        if (
            not all(isinstance(b, Branch) for b in branches)
            or len(branches) < 2
            or len(set(map(id, branches))) != len(branches)
        ):
            raise ValueError("Expected at least two distinct branches")
        object.__setattr__(self, "branches", branches)
