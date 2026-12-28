"""Prepare native Warp operations with stable array arguments for fixed steps."""

import os
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial
from typing import Any

import warp as wp

from ..arrays import Control, Data, Parameters


class FieldTables:
    """Own device descriptors and the current input buffers they point to."""

    def __init__(self) -> None:
        self.keep_alive: list[Any] = []
        self.tables: dict[Callable, wp.array] = {}
        self.sources: dict[Callable, Data] = {}

    def bind(self, builder: Callable, source: Data) -> wp.array:
        """Reserve one private descriptor table per input layout.

        Args:
            builder: Mechanical or actuator field selector.
            source: Parameters or commands for this rollout.

        Returns:
            Stable device array used by both step directions.
        """
        if builder not in self.tables:
            self.tables[builder] = wp.clone(builder(source))
            self.sources[builder] = source
        return self.tables[builder]

    def refresh(self, params: Parameters, control: Control | None) -> None:
        """Refresh replaced views while reading in-place edits directly.

        Args:
            params: Current physical fields.
            control: Current command fields, if bound.

        Returns:
            None. Update device descriptors before their first use.
        """
        for builder, old in self.sources.items():
            source = params if isinstance(old, Parameters) else control
            if source is not old:
                wp.copy(self.tables[builder], builder(source))
                self.sources[builder] = source


# Only operations explicitly routed through this module take part. Scope the
# builder to the synchronous traversal of one step and restore it on errors.
_Batch = tuple[list[Callable], FieldTables]
_current: ContextVar[_Batch | None] = ContextVar("warp_step", default=None)


@contextmanager
def prepare(tables: FieldTables) -> Iterator[list[Callable]]:
    """Collect one ordered step without executing its kernels.

    Args:
        tables: Descriptor storage shared by the two step directions.

    Yields:
        Launches, clears and device copies in submission order.
    """
    calls = []
    token = _current.set((calls, tables))
    try:
        yield calls
    finally:
        _current.reset(token)


def fields(builder: Callable, source: Data) -> wp.array:
    """Resolve field descriptors for a direct call or a prepared step.

    Args:
        builder: Field selector bound to the model group.
        source: Physical parameters or actuator commands.

    Returns:
        Table of native field views.
    """
    batch = _current.get()
    if batch is None:
        return builder(source)
    return batch[1].bind(builder, source)


def launch(
    kernel: Any,
    dim: Any,
    *,
    inputs: list,
    device: Any,
    outputs: list | None = None,
    block_dim: int = 256,
) -> None:
    """Submit a kernel or keep its typed launch command for later execution.

    Args:
        kernel: Native Warp kernel.
        dim: Thread dimensions.
        inputs: Kernel operands in declaration order.
        device: Runtime device.
        outputs: Optional destination buffers.
        block_dim: Threads per CUDA block for direct and prepared execution.

    Returns:
        None. A prepared command retains its bound array arguments.
    """
    batch = _current.get()
    command = wp.launch(
        kernel,
        dim=dim,
        inputs=inputs,
        outputs=outputs or [],
        device=device,
        record_cmd=batch is not None,
        block_dim=block_dim,
    )
    if batch is not None and command is not None:
        batch[1].keep_alive.extend((inputs, outputs))
        batch[0].append(command.launch)


def zero(array: wp.array) -> None:
    """Clear a buffer before every use, including the first prepared step.

    Args:
        array: Accumulation or diagnostic buffer.

    Returns:
        None. Clear immediately or enqueue the clear in order.
    """
    batch = _current.get()
    if batch is None:
        array.zero_()
    else:
        batch[0].append(array.zero_)


def copy(target: wp.array, source: wp.array) -> None:
    """Preserve device copies between mechanics and integration stages.

    Args:
        target: Stage output.
        source: Workspace field.

    Returns:
        None. Copy immediately or enqueue the copy in order.
    """
    batch = _current.get()
    if batch is None:
        wp.copy(target, source)
    else:
        batch[0].append(partial(wp.copy, target, source))


def retain(value: Any) -> None:
    """Keep indirect descriptor operands alive through the last launch.

    Args:
        value: The underlying arrays referenced by a descriptor table.
    """
    batch = _current.get()
    if batch is not None:
        batch[1].keep_alive.append(value)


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


def _run_ranges(pool: ThreadPoolExecutor, commands: list[Callable]) -> None:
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


def execute(command: Callable[[], None]) -> None:
    """Run a prepared operation now or append it to a fixed step.

    Args:
        command: A complete operation on stable workspace arrays.

    Returns:
        None. Preserve submission order within the active step.
    """
    batch = _current.get()
    if batch is None:
        command()
    else:
        batch[0].append(command)


def world_commands(
    pool: ThreadPoolExecutor,
    num_threads: int,
    num_worlds: int,
    kernel: Any,
    inputs: list,
    outputs: list,
    device: Any,
) -> Callable[[], None]:
    """Bind a fused kernel to a partition of its local CPU rows.

    Args:
        pool: Runtime workers.
        num_threads: Maximum parallel launches.
        num_worlds: Rows in this layout.
        kernel: Fused kernel accepting the first local row as its first argument.
        inputs: Stable workspace descriptors and operation arguments.
        outputs: Per-world native result and diagnostic buffers.
        device: Warp CPU device.

    Returns:
        A callable that completes every local range before returning.
    """
    count = min(num_threads, num_worlds)
    commands = []
    first = 0
    for index in range(count):
        end = (index + 1) * num_worlds // count
        command = wp.launch(
            kernel,
            dim=end - first,
            inputs=[first, *inputs],
            outputs=outputs,
            device=device,
            block_dim=32,
            record_cmd=True,
        )
        commands.append(command.launch)
        first = end
    return partial(_run_ranges, pool, commands)
