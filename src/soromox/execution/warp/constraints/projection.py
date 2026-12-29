"""Bounded Newton corrections across independent worlds."""

from typing import Any

import warp as wp


@wp.kernel(enable_backward=False)
def check_position_kernel(
    gap: wp.array2d[wp.float64],
    bilateral: int,
    tolerance: wp.float64,
    max_iterations: int,
    counts: wp.array[int],
    active: wp.array[int],
    running: wp.array[int],
) -> None:
    """Request another correction if any world still violates a row.

    Args:
        gap: Signed position errors.
        bilateral: Leading rows requiring two-sided checks.
        tolerance: Maximum absolute violation.
        max_iterations: Per-world correction budget.
        counts: Number of accepted corrections by world.
        active: Worlds requiring a correction.
        running: Shared loop condition, cleared before this kernel.

    Returns:
        None. Set the shared flag and overwrite every active flag.
    """
    w = wp.tid()
    active[w] = 0
    if counts[w] < max_iterations:
        for row in range(gap.shape[1]):
            value = gap[w, row]
            if value < -tolerance or (row < bilateral and value > tolerance):
                active[w] = 1
                wp.atomic_max(running, 0, 1)
                break


@wp.kernel(enable_backward=False)
def accept_correction_kernel(
    q: wp.array2d[Any],
    candidate: wp.array2d[Any],
    counts: wp.array[int],
    active: wp.array[int],
) -> None:
    """Commit only corrections requested by the last position check.

    Args:
        q: Private projection iterate.
        candidate: Retracted configuration.
        counts: Per-world correction counts.
        active: Worlds still being corrected.

    Returns:
        None. Update the iterate and its counters.
    """
    w = wp.tid()
    if active[w] != 0:
        for j in range(q.shape[1]):
            q[w, j] = candidate[w, j]
        counts[w] += 1
