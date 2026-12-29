"""Ordered selections of mechanical coordinates and actuator channels."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .views import Actuator, CoordinateView, Entity, Joint, Link

if TYPE_CHECKING:
    from .model import Model


def _columns(blocks: Iterable[slice]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Expand contiguous source blocks in request order.

    Args:
        blocks: Half-open layout slices, including empty blocks.

    Returns:
        Source columns and local block boundaries, starting at zero.
    """
    indices: list[int] = []
    offsets = [0]
    for block in blocks:
        indices.extend(range(block.start, block.stop))
        offsets.append(len(indices))
    return tuple(indices), tuple(offsets)


def _validate(items: tuple[Entity, ...]) -> None:
    """Check ownership and uniqueness after expanding all paths.

    Args:
        items: Ordered model views of the selected targets.

    Raises:
        ValueError: If there is no target, an overlap or a foreign owner.
    """
    if not items:
        raise ValueError("A selection needs at least one handle")
    if any(item.owner is not items[0].owner for item in items):
        raise ValueError("A selection cannot span different model builds")
    if len(set(items)) != len(items):
        raise ValueError("Duplicate handle or overlapping selections")


def _parent(item: Link | Joint) -> Link | Joint | None:
    """Walk one edge of the alternating joint and link tree.

    Args:
        item: Current primary joint or link.

    Returns:
        Incoming joint, parent link or None just above the world mount.
    """
    model = item.owner
    if isinstance(item, Link):
        return model.incoming_joint(item)
    parent = model.link_layouts[item.index].parent_index
    return None if parent is None else model[model.link_layouts[parent].link]


@dataclass(frozen=True, slots=True)
class CoordinateSelection:
    """Gather configuration and velocity columns in the order of a tuple.

    Args:
        items: Disjoint links, joints and scalar coordinates from one build.

    Raises:
        TypeError: If any item has no mechanical coordinates.
        ValueError: If the selection is empty, repeated or spans models.
    """

    items: tuple[Link | Joint | CoordinateView, ...]
    """Selected views in request order, including zero-width entries."""
    q_indices: tuple[int, ...] = field(init=False)
    """Configuration columns in the full model."""
    q_offsets: tuple[int, ...] = field(init=False)
    """Boundaries of each item in the gathered configuration."""
    v_indices: tuple[int, ...] = field(init=False)
    """Velocity columns in the full model."""
    v_offsets: tuple[int, ...] = field(init=False)
    """Boundaries of each item in the gathered velocity."""

    def __post_init__(self) -> None:
        """Freeze the sequence and resolve both maps once."""
        items = tuple(self.items)
        if not all(isinstance(item, (Link, Joint, CoordinateView)) for item in items):
            raise TypeError(
                "Coordinate selections require links, joints or scalar coordinates"
            )
        _validate(items)
        object.__setattr__(self, "items", items)
        layouts = tuple(
            item if isinstance(item, CoordinateView) else item.layout for item in items
        )
        q, q_offsets = _columns(layout.q for layout in layouts)
        v, v_offsets = _columns(layout.v for layout in layouts)
        if any(isinstance(item, CoordinateView) for item in items) and len(
            set(q)
        ) != len(q):
            raise ValueError("Duplicate coordinate or overlapping selections")
        object.__setattr__(self, "q_indices", q)
        object.__setattr__(self, "q_offsets", q_offsets)
        object.__setattr__(self, "v_indices", v)
        object.__setattr__(self, "v_offsets", v_offsets)

    @property
    def owner(self) -> Model:
        """Identify the build for this selection.

        Returns:
            The model shared by the selected handles.
        """
        return self.items[0].owner

    @property
    def links(self) -> tuple[Link, ...]:
        """Select just the links.

        Returns:
            Link views in their selected order.
        """
        return tuple(item for item in self.items if isinstance(item, Link))

    @property
    def joints(self) -> tuple[Joint, ...]:
        """Select just the incoming joints.

        Returns:
            Joint views in their selected order.
        """
        return tuple(item for item in self.items if isinstance(item, Joint))

    @property
    def num_generalized_coordinates(self) -> int:
        """Count the selected configuration entries.

        Returns:
            Configuration width per world.
        """
        return len(self.q_indices)

    @property
    def num_generalized_velocities(self) -> int:
        """Count the selected velocity entries.

        Returns:
            Velocity width per world.
        """
        return len(self.v_indices)


@dataclass(frozen=True, slots=True, init=False)
class Chain(CoordinateSelection):
    """Select the inclusive primary path returned by `model[start:end]`."""

    def __init__(self, start: Link | Joint, end: Link | Joint) -> None:
        """Walk back to the start without scanning sibling subtrees.

        Args:
            start: First included link or joint.
            end: Last included link or joint.

        Raises:
            TypeError: If either endpoint is not a link or joint.
            ValueError: If start is not an ancestor of end in the same model.
        """
        if not isinstance(start, (Link, Joint)) or not isinstance(end, (Link, Joint)):
            raise TypeError("Chain endpoints must be links or joints")
        path = [end]
        while path[-1] != start:
            parent = _parent(path[-1])
            if parent is None:
                raise ValueError("Chain endpoints must follow a directed primary path")
            path.append(parent)
        CoordinateSelection.__init__(self, tuple(reversed(path)))


@dataclass(frozen=True, slots=True)
class ActuatorSelection:
    """Gather commands and physical memory by actuator.

    Args:
        items: Distinct actuators in request order.

    Raises:
        TypeError: If an item is not an actuator.
        ValueError: If the selection is empty, repeated or spans models.
    """

    items: tuple[Actuator, ...]
    """Actuators in request order."""
    u_indices: tuple[int, ...] = field(init=False)
    """Command columns in the full model."""
    u_offsets: tuple[int, ...] = field(init=False)
    """Boundaries in the gathered commands."""
    actuator_state_indices: tuple[int, ...] = field(init=False)
    """Physical memory columns in the full model."""
    actuator_state_offsets: tuple[int, ...] = field(init=False)
    """Boundaries in the gathered memory, including stateless drives."""

    def __post_init__(self) -> None:
        """Resolve input and state channels independently."""
        items = tuple(self.items)
        if not all(isinstance(item, Actuator) for item in items):
            raise TypeError("Actuator selections require actuators")
        _validate(items)
        object.__setattr__(self, "items", items)
        u, u_offsets = _columns(item.u for item in items)
        state, state_offsets = _columns(item.actuator_state for item in items)
        object.__setattr__(self, "u_indices", u)
        object.__setattr__(self, "u_offsets", u_offsets)
        object.__setattr__(self, "actuator_state_indices", state)
        object.__setattr__(self, "actuator_state_offsets", state_offsets)

    @property
    def owner(self) -> Model:
        """Identify the build for these commands and states.

        Returns:
            The model shared by the selected actuators.
        """
        return self.items[0].owner
