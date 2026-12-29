"""Group independent tree nodes by depth and parent ownership."""

from dataclasses import dataclass
from itertools import groupby

import numpy as np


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


@dataclass(frozen=True)
class LevelRun:
    """Consecutive levels with a constant number of nodes.

    Attributes:
        nodes: Storage indices by depth and position within the level.
        parent_indices: Parent positions within the preceding level. Roots
            use zero to select the common initial value.
    """

    nodes: np.ndarray
    parent_indices: np.ndarray


@dataclass(frozen=True)
class LevelSchedule:
    """Static batches for a tree traversal in either direction.

    Attributes:
        runs: Groups of levels from roots to leaves.
        order: Gather from depth order back to storage order.
    """

    runs: tuple[LevelRun, ...]
    order: np.ndarray

    @classmethod
    def from_parents(cls, parents: np.ndarray) -> "LevelSchedule":
        """Resolve parent offsets and the inverse permutation once per layout.

        Args:
            parents: Parent indices in storage order, negative for roots.

        Returns:
            Read-only index tables, empty for an empty tree.

        Raises:
            ValueError: If parents do not precede their children.
        """
        levels = dependency_levels(parents)
        positions = np.empty(len(parents), dtype=np.int32)
        for level in levels:
            positions[level] = np.arange(len(level))
        runs = []
        for _, group in groupby(levels, key=len):
            nodes = np.stack(list(group))
            previous = parents[nodes]
            offsets = np.where(previous < 0, 0, positions[previous.clip(min=0)])
            nodes.setflags(write=False)
            offsets.setflags(write=False)
            runs.append(LevelRun(nodes, offsets))
        order = np.empty(len(parents), dtype=np.int32)
        if levels:
            order[np.concatenate(levels)] = np.arange(len(parents))
        order.setflags(write=False)
        return cls(tuple(runs), order)
