"""Bind native Warp launches to contiguous CPU world ranges."""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import TYPE_CHECKING, Any, TypeVar

import warp as wp

from ....arrays import Data
from ...layouts import varying_mounts
from .. import run_sequence
from .workers import run_world_ranges

if TYPE_CHECKING:
    from ....runtime import ModelRuntime

_Data = TypeVar("_Data", bound=Data)


def world_ranges(num_worlds: int, num_threads: int) -> tuple[slice, ...]:
    """Divide a homogeneous layout among the available workers.

    Args:
        num_worlds: Number of independent rows in the layout.
        num_threads: Maximum concurrent workers.

    Returns:
        Ordered, nonempty ranges covering all rows exactly once.
    """
    count = min(num_threads, num_worlds)
    return tuple(
        slice(i * num_worlds // count, (i + 1) * num_worlds // count)
        for i in range(count)
    )


def cpu_world_commands(
    pool: ThreadPoolExecutor,
    num_threads: int,
    num_worlds: int,
    kernel: Any,
    inputs: list,
    outputs: list,
    following: list[tuple[Any, list, list]] | None = None,
) -> Callable[[], None]:
    """Bind a fused Warp kernel to disjoint ranges of worlds on the CPU.

    Args:
        pool: Runtime workers.
        num_threads: Maximum parallel launches.
        num_worlds: Rows in this layout.
        kernel: Fused kernel accepting the first local row as its first argument.
        inputs: Stable workspace descriptors and operation arguments.
        outputs: Per-world native result and diagnostic buffers.
        following: Further kernels reading and writing only their own world.

    Returns:
        A callable that completes every local range before returning.
    """
    commands = bind_world_ranges(
        num_threads, num_worlds, kernel, inputs, outputs, following
    )
    return join_world_ranges(pool, num_threads, commands)


def bind_world_ranges(
    num_threads: int,
    num_worlds: int,
    kernel: Any,
    inputs: list,
    outputs: list,
    following: list[tuple[Any, list, list]] | None = None,
) -> list[Callable[[], None]]:
    """Prepare independent commands for one model.

    Args:
        num_threads: Available workers.
        num_worlds: Local row count.
        kernel: First operation on each range.
        inputs: Operands after the row offset.
        outputs: Local destinations.
        following: Further operations on the same rows.

    Returns:
        One command per nonempty range.
    """
    kernels = [(kernel, inputs, outputs), *(following or ())]
    commands = []
    for rows in world_ranges(num_worlds, num_threads):
        first, end = rows.start, rows.stop
        launches = [
            wp.launch(
                kernel,
                dim=end - first,
                inputs=[first, *operands],
                outputs=destinations,
                device="cpu",
                record_cmd=True,
            ).launch
            for kernel, operands, destinations in kernels
        ]
        commands.append(
            launches[0] if len(launches) == 1 else partial(run_sequence, launches)
        )
    return commands


def join_world_ranges(
    pool: ThreadPoolExecutor, num_threads: int, commands: list[Callable[[], None]]
) -> Callable[[], None]:
    """Schedule independent ranges with one completion barrier.

    Args:
        pool: Workers shared across models.
        num_threads: Maximum number of jobs submitted together.
        commands: Disjoint ranges in any model.

    Returns:
        A replayable operation that drains all workers before returning.
    """
    workers = min(num_threads, len(commands))
    if len(commands) > workers:
        commands = [partial(run_sequence, commands[i::workers]) for i in range(workers)]
    device = wp.get_device("cpu")

    def execute() -> None:
        """Record every range on the capturing thread or dispatch to workers.

        Returns:
            None. The CPU recorder only sees launches on the caller thread.
        """
        if device.is_capturing:
            run_sequence(commands)
        else:
            run_world_ranges(pool, commands)

    return execute


class WorldPartition:
    """Local workspace owner with views into a contiguous range of CPU worlds."""

    def __init__(self, runtime: "ModelRuntime", rows: slice) -> None:
        """Create a serial runtime for one worker in a homogeneous layout.

        Args:
            runtime: Runtime owning the worker pool and physical model.
            rows: Contiguous local range within that layout.

        Returns:
            None. The partition owns its runtime and bound views.
        """
        self.rows = rows
        model = runtime.models[0]
        if model not in runtime._frame_rows and any(
            len(frame.coordinate) != runtime.num_worlds
            for frame in varying_mounts(model)
        ):
            raise ValueError("Incorrect number of frame rows")
        self.runtime = model.prepare(
            backend="warp",
            device=runtime.device,
            dtype=runtime.dtype,
            num_worlds=rows.stop - rows.start,
            num_threads=1,
            forward_dynamics_solver=runtime.forward_dynamics_solver,
            max_concurrent_loads=runtime.max_concurrent_loads,
        )
        original = range(runtime.num_worlds)
        self.runtime._world_ids = tuple(getattr(runtime, "_world_ids", original)[rows])
        self.runtime._frame_rows[model] = tuple(
            runtime._frame_rows.get(model, original)[rows]
        )
        self._views: dict[type, tuple[Data, Data]] = {}

    def array(self, values: wp.array) -> wp.array:
        """Select the worker's rows of a contiguous field.

        Args:
            values: Whole layout buffer or a broadcast value.

        Returns:
            A view or a correctly sized empty field for zero width coordinates.
        """
        if values.shape[0] == 1:
            return values
        if not values.size:
            return wp.empty(
                (self.runtime.num_worlds, *values.shape[1:]),
                dtype=values.dtype,
                device=values.device,
            )
        return values[self.rows]

    def view(self, source: _Data) -> _Data:
        """Bind local fields, keeping shared parameters and controls broadcast.

        Args:
            source: Full layout input or private working state.

        Returns:
            Local container whose arrays follow edits to the original storage.
        """
        cached = self._views.get(type(source))
        if cached is not None and cached[0] is source:
            return cached[1]
        result = type(source)(
            self.runtime, {k: self.array(v) for k, v in source._leaves.items()}
        )
        self._views[type(source)] = source, result
        return result
