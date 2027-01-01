"""Index mixed layouts without padding their data buffers."""

from collections.abc import Sequence

import numpy as np
import warp as wp


def layout_work_ranges(
    sizes: Sequence[int], device: wp.Device
) -> tuple[int, wp.array] | None:
    """Build the inclusive thread bounds used by ``locate_work``.

    Args:
        sizes: Thread counts in descriptor order, including empty layouts.
        device: CUDA device that owns the descriptor table.

    Returns:
        Total thread count and inclusive bounds, or None for an empty launch.
    """
    total = sum(sizes)
    if not total:
        return None
    return total, wp.array(np.cumsum(sizes) - 1, dtype=int, device=device)


@wp.func
def locate_work(ends: wp.array[int], index: int) -> tuple[int, int]:
    """Resolve a flat work index without padding models to the largest layout.

    Args:
        ends: Inclusive final thread index per model.
        index: Global thread index.

    Returns:
        Model index and local thread index.
    """
    group = wp.lower_bound(ends, index)
    local = index
    if group > 0:
        local -= ends[group - 1] + 1
    return group, local


def lanes_per_world(width: int) -> int:
    """Choose an aligned subgroup for rows of a matrix or motion columns.

    Args:
        width: Number of independent rows or columns.

    Returns:
        Next power of two up to one warp. Wider inputs use repeated passes.
    """
    return min(32, 1 << (max(1, width) - 1).bit_length())


def aligned_thread_count(tasks: int, width: int) -> int:
    """Align the next model's first subgroup to a CUDA warp boundary.

    Args:
        tasks: Number of independent tasks for this model.
        width: Lanes assigned to each task.

    Returns:
        Number of launch threads, including any inactive trailing lanes.
    """
    return ((tasks * width + 31) // 32) * 32
