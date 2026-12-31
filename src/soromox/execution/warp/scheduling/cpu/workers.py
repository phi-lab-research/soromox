"""Manage CPU workers for disjoint world ranges."""

import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, wait


def cpu_workers(
    num_worlds: int, num_threads: int | None
) -> tuple[int, ThreadPoolExecutor | None]:
    """Select a worker budget for independent Warp CPU worlds.

    Args:
        num_worlds: Total number of runtime rows.
        num_threads: Requested limit or None for the process CPU affinity.

    Returns:
        Effective concurrency and a pool that starts workers on first use.
        A single row or explicit serial execution needs no pool.
    """
    if num_threads is None:
        num_threads = (
            len(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else os.cpu_count() or 1
        )
    count = min(num_threads, num_worlds)
    if count == 1:
        return count, None
    return count, ThreadPoolExecutor(count, thread_name_prefix="soromox")


def run_world_ranges(
    pool: ThreadPoolExecutor, commands: list[Callable[[], None]]
) -> None:
    """Run disjoint native CPU launches and join before consuming their output.

    Args:
        pool: Persistent workers shared by the runtime's layouts.
        commands: Prebound kernel launches in world order.

    Returns:
        None. All writes complete even if a worker raises.
    """
    futures = []
    try:
        for command in commands:
            futures.append(pool.submit(command))
        for future in futures:
            future.result()
    except BaseException:
        if futures:
            wait(futures)
        raise
