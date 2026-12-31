"""Index mixed layouts without padding their data buffers."""

import warp as wp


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
