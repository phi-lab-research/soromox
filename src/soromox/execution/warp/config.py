"""Internal launch configuration shared by Warp dynamics executors."""

from __future__ import annotations

from soromox.execution.config import default_gvs_block_dim


def gvs_block_dim(num_dofs: int, *, gpu: bool) -> int:
    """Return the GVS launch configuration for the target device.

    Args:
        num_dofs: Number of active generalized coordinates.
        gpu: Whether execution targets a GPU. CPU execution uses one lane.

    Returns:
        One lane for CPU execution. GPU execution rounds the coordinate count
        plus two force columns up to a multiple of 64, capped at 320 threads.
    """

    if not gpu:
        return 1
    return default_gvs_block_dim(num_dofs)


__all__ = [
    "gvs_block_dim",
]
