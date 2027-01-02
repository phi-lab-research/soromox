"""Partition tree motion into independently eliminable coordinate blocks."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from ..queries import UnsupportedQueryError
from . import traversal
from .scheduling import LevelSchedule


@dataclass(frozen=True)
class BlockSchedule:
    """Describe a shared elimination order for a tree traversal.

    Attributes:
        blocks: First and exclusive last velocity, parent block, incoming
            motion node and half-open range in sources for each block.
        sources: Motion node, mass site and child block. A negative site
            identifies a child contribution instead of a distributed mass.
        prefixes: Node, previous local node, column offset and increment width.
        width: Maximum number of local velocity coordinates.
    """

    blocks: np.ndarray
    sources: np.ndarray
    prefixes: np.ndarray
    width: int

    @cached_property
    def independent_blocks(self) -> np.ndarray:
        """Identify roots with no moving descendants.

        Returns:
            A mask in block order, true for each isolated component.
        """
        parents = self.blocks[:, 2]
        isolated = parents < 0
        isolated[parents[~isolated]] = False
        return isolated

    @cached_property
    def local_columns(self) -> np.ndarray:
        """Map each velocity index to its column within the owning block.

        Returns:
            Local indices in generalized velocity order.
        """
        first, stop = self.blocks[:, :2].T
        return np.arange(sum(stop - first), dtype=np.int32) - np.repeat(
            first, stop - first
        )

    def block_targets(self, num_sites: int) -> np.ndarray:
        """Trace active block boundaries from each site to the root.

        Args:
            num_sites: Number of mass targets, including stationary ones.

        Returns:
            Last moving node by site and block. Inactive columns select
            the identity node, whose motion is zero.
        """
        outgoing = np.zeros((num_sites, len(self.blocks)), dtype=np.int32)
        for owner, (*_, begin, end) in enumerate(self.blocks):
            for node, site, _ in self.sources[begin:end]:
                if site < 0:
                    continue
                block = owner
                while block >= 0:
                    parent, anchor = self.blocks[block, 2:4]
                    outgoing[site, block] = node
                    node, block = anchor, parent
        return outgoing

    @cached_property
    def levels(self) -> LevelSchedule | None:
        """Prepare level runs only for branching block layouts.

        Returns:
            Shared indexing for the inward and outward passes, or None for a chain.
        """
        parents = self.blocks[:, 2]
        if np.array_equal(parents, np.arange(len(parents)) - 1):
            return None
        return LevelSchedule.from_parents(parents)


def elimination_schedule(
    motion_traversal: traversal.Traversal,
    coupled_joint_blocks: tuple[tuple[int, int], ...] = (),
) -> BlockSchedule:
    """Assign each velocity to one joint or strain block in parent order.

    Quadrature samples share the same coefficients. For a metric attachment
    or world-dependent endpoint, clipping may give later cells several distinct
    incoming poses. Keep those cells together so each block has one entrance.

    Args:
        motion_traversal: Parent-relative increments including every distributed and attached mass.
        coupled_joint_blocks: Half-open velocity ranges coupled by implicit joint loads.

    Returns:
        Static ranges shared across the worlds of one prepared model.

    Raises:
        UnsupportedQueryError: If motion ranges overlap or lack a common entrance.
    """
    steps = motion_traversal.steps
    ranges = motion_traversal.velocity_ranges()
    kinds = steps[:, traversal.KIND]
    # Only merge links where clipping actually changes a cell entrance.
    entrances: dict[int, int] = {}
    merged: set[int] = set()
    spans: dict[int, tuple[int, int]] = {}
    for node, (start, stop) in enumerate(ranges):
        if kinds[node] != traversal.BACKBONE or start == stop:
            continue
        field = int(steps[node, traversal.FIELD])
        lo, hi = spans.get(field, (start, stop))
        spans[field] = min(start, lo), max(stop, hi)
        parent = int(steps[node, traversal.PARENT])
        if (
            ranges[parent, 0] != start or ranges[parent, 1] != stop
        ) and entrances.setdefault(start, parent) != parent:
            merged.add(field)

    joint_spans = {
        index: (first, stop)
        for first, stop in coupled_joint_blocks
        for index in range(first, stop)
    }
    owners = np.full(len(steps), -1, dtype=np.int32)
    last = np.zeros(len(steps), dtype=np.int32)
    groups: dict[int, tuple[int, int, int]] = {}
    prefixes = []
    for node in range(1, len(steps)):
        parent = int(steps[node, traversal.PARENT])
        previous, attach = owners[parent], last[parent]
        start, stop = ranges[node]
        if start == stop:
            owners[node], last[node] = previous, attach
            continue
        field = int(steps[node, traversal.FIELD])
        first, end = (
            spans[field]
            if kinds[node] == traversal.BACKBONE and field in merged
            else joint_spans.get(start, (start, stop))
        )
        if previous == first:
            prefixes.append((node, attach, start - first, stop - start))
        elif groups.setdefault(first, (end, previous, attach)) != (
            end,
            previous,
            attach,
        ):
            raise UnsupportedQueryError(
                "Recursive block requires a unique incoming motion"
            )
        owners[node], last[node] = first, node

    starts = sorted(groups)
    indices = {first: i for i, first in enumerate(starts)}
    sources: list[list[tuple[int, int, int]]] = [[] for _ in starts]
    for first, (_, previous, attach) in groups.items():
        if previous >= 0:
            sources[indices[previous]].append((attach, -1, indices[first]))
    for site, node in enumerate(motion_traversal.targets):
        if owners[node] >= 0:
            sources[indices[owners[node]]].append((last[node], site, -1))

    rows = []
    blocks = []
    cursor = width = 0
    for first, items in zip(starts, sources, strict=True):
        end, previous, attach = groups[first]
        if first != cursor or previous >= first:
            raise UnsupportedQueryError("Expected disjoint parent-ordered coordinates")
        blocks.append(
            (
                first,
                end,
                indices.get(previous, -1),
                attach,
                len(rows),
                len(rows) + len(items),
            )
        )
        rows.extend(items)
        cursor = end
        width = max(width, end - first)
    if cursor != len(motion_traversal.strain_basis.components):
        raise UnsupportedQueryError("Incomplete recursive coordinate partition")
    return BlockSchedule(
        np.asarray(blocks, np.int32).reshape(-1, 6),
        np.asarray(rows, np.int32).reshape(-1, 3),
        np.asarray(prefixes, np.int32).reshape(-1, 4),
        int(width),
    )
