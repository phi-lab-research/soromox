"""Immutable rooted mechanisms with separate loop constraints."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, replace
from typing import Literal

from .frames import Frame, FrameBinding, Vector3, _vector
from .specs import InertiaSpec, JointSpec, LinkSpec


@dataclass(frozen=True, slots=True)
class Connection:
    """Primary edge from a material or rigid frame to a child's base."""

    parent: Frame
    child: LinkSpec
    joint: JointSpec = field(default_factory=JointSpec.fixed)

    def __post_init__(self):
        if not isinstance(self.parent, Frame) or not isinstance(
            self.parent.owner, LinkSpec
        ):
            raise ValueError("A primary parent must be a frame on a link")
        self.parent._validate_attachment()
        if not isinstance(self.child, LinkSpec) or not isinstance(
            self.joint, JointSpec
        ):
            raise TypeError("A connection requires a link and a joint")
        if self.joint.kind in ("free", "planar"):
            raise ValueError("Free and planar joints must mount the root")


@dataclass(frozen=True, slots=True)
class Closure:
    """Coincident frame origins (point) or coincident full poses (weld)."""

    name: str
    first: Frame
    second: Frame
    kind: Literal["point", "weld"]

    def __post_init__(self):
        if self.kind not in ("point", "weld"):
            raise ValueError("A closure must be point or weld")
        for endpoint in (self.first, self.second):
            if not isinstance(endpoint, Frame):
                raise TypeError("A closure requires two frames")
            endpoint._validate_attachment()
        if self.first == self.second:
            raise ValueError("A closure needs two distinct frames")


@dataclass(frozen=True, slots=True, eq=False)
class ModelSpec:
    """One physical tree with optional closures and concentrated inertias.

    The root joint connects the world to the first link. Author incrementally
    with attach() or pass all connections at once, in any order, for a single
    linear validation pass. Public link and joint tuples follow author order.
    """

    root: LinkSpec
    root_joint: JointSpec = field(default_factory=JointSpec.fixed)
    connections: tuple[Connection, ...] = ()
    closures: tuple[Closure, ...] = ()
    inertias: tuple[InertiaSpec, ...] = ()
    gravity: Vector3 = (0.0, 0.0, -9.81)

    def __post_init__(self):
        if not isinstance(self.root, LinkSpec) or not isinstance(
            self.root_joint, JointSpec
        ):
            raise TypeError("Expected a root link and root joint")
        object.__setattr__(self, "gravity", _vector(self.gravity, 3, "gravity"))
        for key, cls in (
            ("connections", Connection),
            ("closures", Closure),
            ("inertias", InertiaSpec),
        ):
            items = tuple(getattr(self, key))
            if not all(isinstance(item, cls) for item in items):
                raise TypeError(f"Expected {cls.__name__} entries in {key}")
            object.__setattr__(self, key, items)

        links = {self.root}
        children = defaultdict(list)
        for edge in self.connections:
            if edge.child is self.root:
                raise ValueError("A primary edge to the root would form a cycle")
            if edge.child in links:
                raise ValueError("A link cannot have multiple primary parents")
            links.add(edge.child)
            children[edge.parent.owner].append(edge.child)
        if not links.issuperset(children):
            raise ValueError("Primary parent belongs to a link outside the model")

        # With one incoming edge per non-root, an unreachable component
        # necessarily contains a cycle. Avoid recursion for long rods.
        pending = [self.root]
        visited = 0
        while pending:
            parent = pending.pop()
            pending.extend(children.get(parent, ()))
            visited += 1
        if visited != len(links):
            raise ValueError("Primary cycle disconnected from the root")

        joints = set()
        for joint in self.joints:
            for handle in (joint, *joint.motions):
                if handle in joints:
                    raise ValueError("A joint or motion may occur only once in a model")
                joints.add(handle)

        owners = links.union(self.joints)
        for closure in self.closures:
            for frame in (closure.first, closure.second):
                if frame.owner is not None and frame.owner not in owners:
                    raise ValueError("Invalid closure frame owner")
        if len(set(self.inertias)) != len(self.inertias):
            raise ValueError("An attached inertia may occur only once")
        for inertia in self.inertias:
            frame = inertia.frame
            if frame.owner not in owners:
                raise ValueError("Invalid inertia frame owner")
            if (
                frame.owner is self.root_joint
                and frame.binding is FrameBinding.PARENT_ANCHOR
            ):
                raise ValueError(
                    "Cannot mount inertia on the world side of the root joint"
                )

    @property
    def links(self) -> tuple[LinkSpec, ...]:
        return (self.root, *(edge.child for edge in self.connections))

    @property
    def joints(self) -> tuple[JointSpec, ...]:
        """Incoming joints aligned with links, including the world mount."""
        return (self.root_joint, *(edge.joint for edge in self.connections))

    def attach(
        self, child: LinkSpec, *, parent: Frame, joint: JointSpec | None = None
    ) -> ModelSpec:
        """Return a new tree, welding the child to the parent by default."""
        edge = Connection(parent, child, JointSpec.fixed() if joint is None else joint)
        return replace(self, connections=(*self.connections, edge))

    def with_inertias(self, *inertias: InertiaSpec) -> ModelSpec:
        return replace(self, inertias=(*self.inertias, *inertias))

    def constrain(
        self, name: str, first: Frame, second: Frame, *, kind: Literal["point", "weld"]
    ) -> ModelSpec:
        """Close a loop without changing any primary parent."""
        closure = Closure(name, first, second, kind)
        return replace(self, closures=(*self.closures, closure))
