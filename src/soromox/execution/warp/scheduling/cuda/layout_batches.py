"""Bind heterogeneous CUDA work over stable working buffers."""

from typing import Any

import numpy as np
import warp as wp

from ....arrays import State
from .. import commands as submit


def can_batch_layouts(state: State) -> bool:
    """Check whether layout descriptors can be bound to a step.

    Args:
        state: Working fields read by the prepared launches.

    Returns:
        True during preparation with double precision working storage. A
        captured graph can replay the prepared tables. Live capture and tape
        require direct arguments when the addresses were not bound in advance.
    """
    run = state.runtime
    return (
        run.device.is_cuda
        and len(run.groups) > 1
        and submit.is_preparing()
        and run.device.runtime.tape is None
        and not run.device.is_capturing
        and all(x.dtype == wp.float64 for x in state._leaves.values())
    )


def bind_layout_descriptors(descriptor: Any, rows: list, device: Any) -> wp.array:
    """Bind the stable rollout views once for all stages sharing the table.

    Args:
        descriptor: Warp structure type for one layout.
        rows: Ordered layout views.
        device: CUDA device owning the arrays.

    Returns:
        Device table whose indirect inputs stay alive for command replay.
    """
    submit.retain(rows)
    return wp.array(rows, dtype=descriptor, device=device)


def launch_layout_batch(
    kernel: wp.Kernel,
    table: wp.array,
    sizes: list[int],
    device: Any,
    *args: Any,
) -> None:
    """Bind the layout descriptors and inclusive work offsets to one command.

    Args:
        kernel: Kernel using locate_work to select a local row.
        table: Device descriptors in execution order.
        sizes: Number of threads assigned to each layout.
        device: CUDA device owning the arrays.
        *args: Additional arguments shared by all layouts.

    Returns:
        None. Keep referenced buffers alive throughout command replay.
    """
    total = sum(sizes)
    if total:
        ends = wp.array(np.cumsum(sizes) - 1, dtype=int, device=device)
        submit.launch(kernel, total, inputs=[table, ends, *args], device=device)
