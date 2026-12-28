"""Partition tree motion into independently eliminable coordinate blocks."""

from dataclasses import dataclass

import numpy as np

from ..queries import UnsupportedQueryError
from . import traversal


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


def elimination_schedule(path: traversal.Traversal) -> BlockSchedule:
    """Assign each velocity to one joint or strain block in parent order.

    Quadrature samples share the same coefficients. For a metric attachment
    or world-dependent endpoint, clipping may give later cells several distinct
    incoming poses. Keep those cells together so each block has one entrance.

    Args:
        path: Parent-relative increments including every distributed and attached mass.

    Returns:
        Static ranges shared across the worlds of one prepared model.

    Raises:
        UnsupportedQueryError: If motion ranges overlap or lack a common entrance.
    """
    steps = path.steps
    ranges = path.velocity_ranges()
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
            else (start, stop)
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
    for site, node in enumerate(path.targets):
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
    if cursor != len(path.strain_basis.components):
        raise UnsupportedQueryError("Incomplete recursive coordinate partition")
    return BlockSchedule(
        np.asarray(blocks, np.int32).reshape(-1, 6),
        np.asarray(rows, np.int32).reshape(-1, 3),
        np.asarray(prefixes, np.int32).reshape(-1, 4),
        int(width),
    )


def dependency_levels(parents: np.ndarray) -> tuple[np.ndarray, ...]:
    """Group parent-ordered nodes by depth in stable storage order.

    Args:
        parents: Parent indices for motion nodes or coordinate blocks. A
            negative index or the world node's self reference denotes a root.

    Returns:
        Read-only arrays of independent nodes, from roots to deepest leaves.

    Raises:
        ValueError: If a parent does not precede its child.
    """
    levels: list[list[int]] = []
    depths: list[int] = []
    for node, parent in enumerate(parents):
        if parent >= node and (node, parent) != (0, 0):
            raise ValueError("Expected parents before children")
        depth = 0 if parent < 0 or node == 0 else depths[parent] + 1
        depths.append(depth)
        if depth == len(levels):
            levels.append([])
        levels[depth].append(node)
    result = tuple(np.asarray(level, np.int32) for level in levels)
    for indices in result:
        indices.setflags(write=False)
    return result
