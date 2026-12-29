"""Immutable rooted mechanisms with separate loop constraints."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import KW_ONLY, dataclass, field, replace
from typing import Literal

from ._validation import _as_vector
from .actuation.actuators import ActuatorSpec
from .actuation.passive import PassiveElement
from .actuation.validation import validate_loads
from .constraints import (
    Closure,
    Constraint,
    ContactConstraint,
    CoordinateConstraint,
    TransmissionConstraint,
)
from .frames import Frame, FrameBinding, Vector3
from .model import Model
from .spatial_discretization import GVS
from .specs import InertiaSpec, JointSpec, LinkSpec


@dataclass(frozen=True, slots=True)
class Connection:
    """Connect a parent link frame to a child's base.

    Args:
        parent: Link frame with one attachment point per world.
        child: Link receiving this incoming joint.
        joint: Relative motion. Each omitted joint creates a distinct weld.

    Raises:
        TypeError: If the child or joint is the wrong type.
        ValueError: If the parent is invalid or the joint requires a world mount.
    """

    parent: Frame
    """Attachment on the parent link before the parent joint transform."""
    child: LinkSpec
    """Link whose base supplies the child endpoint."""
    _: KW_ONLY
    joint: JointSpec = field(default_factory=JointSpec.fixed)
    """Joint carrying the two local mount transforms and relative motion."""

    def __post_init__(self) -> None:
        """Validate the endpoints and restrict floating bases to the root."""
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


@dataclass(frozen=True, slots=True, eq=False)
class ModelSpec:
    """Describe a rooted mechanism with optional loop constraints.

    Build incrementally with ``attach`` or supply all connections at once for a
    single linear validation pass. Graph membership uses object identity.
    The same physical specification can participate in different models.

    Args:
        root: First link of the tree.
        root_joint: World mount. The default is a new fixed joint.
        connections: Primary edges, in any order. Each non-root link has one.
        constraints: Prescribed scalar coordinates.
        closures: Additional point or weld constraints.
        inertias: Rigid masses attached to links or outer joint anchors.
        actuators: Drives in command, memory and effort channel order.
        passive_elements: Coordinate impedance and cable loads without commands.
        gravity: Uniform acceleration in world axes [m/s²], shape (3,).

    Raises:
        TypeError: If an entry has the wrong specification type.
        ValueError: If the tree is invalid, an object is reused, a frame has an
            invalid owner, an inertia is fixed to the world or gravity is invalid.
    """

    root: LinkSpec
    """Link mounted directly to the world."""
    _: KW_ONLY
    root_joint: JointSpec = field(default_factory=JointSpec.fixed)
    """Incoming joint of the root, including its world and body mounts."""
    connections: tuple[Connection, ...] = ()
    """Primary edges in declaration order."""
    constraints: tuple[Constraint, ...] = ()
    """Prescribed joint and strain coordinates."""
    closures: tuple[Closure, ...] = ()
    """Loop constraints outside the primary tree."""
    inertias: tuple[InertiaSpec, ...] = ()
    """Concentrated masses in addition to the link mass properties."""
    actuators: tuple[ActuatorSpec, ...] = ()
    """Ordered drives, including any shared state within each actuator model."""
    passive_elements: tuple[PassiveElement, ...] = ()
    """Passive loads added to joint properties and intrinsic link elasticity."""
    gravity: Vector3 = (0.0, 0.0, -9.81)
    """World acceleration [m/s²], ordered x, y, z."""

    def __post_init__(self) -> None:
        """Freeze the input sequences and validate tree and attachment ownership."""
        if not isinstance(self.root, LinkSpec) or not isinstance(
            self.root_joint, JointSpec
        ):
            raise TypeError("Expected a root link and root joint")
        object.__setattr__(self, "gravity", _as_vector(self.gravity, 3, "gravity"))
        for key, cls in (
            ("connections", Connection),
            ("closures", Closure),
            ("constraints", Constraint),
            ("inertias", InertiaSpec),
            ("actuators", ActuatorSpec),
            ("passive_elements", PassiveElement),
        ):
            items = tuple(getattr(self, key))
            if not all(isinstance(item, cls) for item in items):
                raise TypeError(f"Invalid entries in {key}")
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

        joint_handles = set()
        for joint in self.joints:
            for handle in (joint, *joint.motions):
                if handle in joint_handles:
                    raise ValueError("A joint or motion may occur only once in a model")
                joint_handles.add(handle)

        owners = links.union(self.joints)
        names = [row.name for row in (*self.closures, *self.constraints)]
        if len(set(names)) != len(names) or not all(names):
            raise ValueError("Constraint names must be nonempty and unique")
        for row in self.constraints:
            if isinstance(row, ContactConstraint) and row.frame.owner not in owners:
                raise ValueError("Contact frame is outside the mechanism")
            if (
                isinstance(row, TransmissionConstraint)
                and row.actuator not in self.actuators
            ):
                raise ValueError("Transmission is outside the mechanism")
            if (
                isinstance(row, CoordinateConstraint)
                and row.coordinate.owner not in owners
            ):
                raise ValueError("Constraint coordinate belongs to another mechanism")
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

        if self.actuators or self.passive_elements:
            validate_loads(self, owners)

    @property
    def links(self) -> tuple[LinkSpec, ...]:
        """List links in the order used by the graph.

        Returns:
            The root followed by each connection's child in declaration order.
        """
        return (self.root, *(edge.child for edge in self.connections))

    @property
    def joints(self) -> tuple[JointSpec, ...]:
        """List the incoming joint of each link.

        Returns:
            The world mount followed by one joint per connection, aligned with
            ``links``. Each compound joint occupies one entry.
        """
        return (self.root_joint, *(edge.joint for edge in self.connections))

    def attach(
        self, child: LinkSpec, *, parent: Frame, joint: JointSpec | None = None
    ) -> ModelSpec:
        """Attach a new link at a frame of an existing link.

        Args:
            child: Link to add to the tree.
            parent: Existing link frame, including an interior material point.
            joint: Incoming motion and mounts. Omit for an identity weld.

        Returns:
            A new model with the connection appended in declaration order.

        Raises:
            TypeError: If the child or joint has the wrong type.
            ValueError: If the parent, connection or resulting tree is invalid.
        """
        edge = Connection(
            parent, child, joint=JointSpec.fixed() if joint is None else joint
        )
        return replace(self, connections=(*self.connections, edge))

    def with_inertias(self, *inertias: InertiaSpec) -> ModelSpec:
        """Mount additional rigid masses on this mechanism.

        Args:
            *inertias: Distinct bodies attached to link frames or joint anchors.

        Returns:
            A new model with the masses appended in the supplied order.

        Raises:
            TypeError: If an argument is not an inertia specification.
            ValueError: If a body is repeated or its frame is outside this model,
                inside a compound joint or on the world side of the root.
        """
        return replace(self, inertias=(*self.inertias, *inertias))

    def with_actuators(self, *actuators: ActuatorSpec) -> ModelSpec:
        """Replace the complete drive sequence.

        Args:
            *actuators: Drives in the desired channel order. Omit to clear.

        Returns:
            A new graph with the supplied drives and existing passive loads.

        Raises:
            TypeError: If a drive has the wrong type.
            ValueError: If a target is foreign or a load repeats.
        """
        return replace(self, actuators=actuators)

    def with_passive_elements(self, *elements: PassiveElement) -> ModelSpec:
        """Replace the complete sequence of additional passive loads.

        Args:
            *elements: Coordinate impedance or elastic cable declarations. Omit to clear.

        Returns:
            A new graph retaining its drives and individual joint properties.

        Raises:
            TypeError: If a passive element has the wrong type.
            ValueError: If a target is foreign or a load repeats.
        """
        return replace(self, passive_elements=elements)

    def with_constraints(self, *constraints: Constraint) -> ModelSpec:
        """Append scalar conditions in declaration order.

        Args:
            *constraints: Prescribed coordinates of this mechanism.

        Returns:
            A new mechanism sharing the original tree.
        """
        return replace(self, constraints=(*self.constraints, *constraints))

    def constrain(
        self, name: str, first: Frame, second: Frame, *, kind: Literal["point", "weld"]
    ) -> ModelSpec:
        """Close a loop between two existing frames.

        Args:
            name: Constraint name for diagnostics.
            first: First model or world frame.
            second: Second model or world frame.
            kind: Match origins with ``"point"`` or full poses with ``"weld"``.

        Returns:
            A new model with the closure appended and the same primary tree.

        Raises:
            TypeError: If either endpoint is not a frame.
            ValueError: If the closure is invalid or an owner is outside the model.
        """
        closure = Closure(name, first, second, kind)
        return replace(self, closures=(*self.closures, closure))

    def build(
        self, *, spatial_discretization: GVS | Mapping[LinkSpec, GVS] | None = None
    ) -> Model:
        """Resolve spatial coordinates and quadrature for this mechanism.

        Args:
            spatial_discretization: One GVS applied independently to every rod
                or a mapping keyed by the exact rod objects. Omit for a tree
                of prescribed bodies. Use GVS.rigid() to freeze rod geometry.

        Returns:
            A new model with joint coordinates before each link's strain
            coordinates, independent of backend and world count.

        Raises:
            TypeError: If a spatial discretization has the wrong type.
            ValueError: If the mapping does not exactly cover the rods, a
                basis violates a strain plane, an impedance target is unavailable
                or the quadrature is insufficient.
        """
        return Model(self, spatial_discretization=spatial_discretization)
