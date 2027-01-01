"""Prepare native Warp commands for mechanical queries and fixed steps."""

from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial
from typing import TYPE_CHECKING, Any

import warp as wp

from ...arrays import Control, Data, Parameters
from . import run_sequence
from .cpu.partitions import cpu_world_commands

if TYPE_CHECKING:
    from ...runtime import ModelRuntime
    from ..mechanics.workspace import _MechanicsBuffers


def buffer_signature(buffers: Iterable[wp.array]) -> tuple:
    """Identify the storage and layout of every directly bound operand.

    Args:
        buffers: Ordered arrays passed to native commands.

    Returns:
        Flat signature to avoid allocating a tuple per array in large batches.
    """
    signature = []
    for array in buffers:
        signature.extend(
            (array.ptr, array.shape, array.strides, array.dtype, array.device)
        )
    return tuple(signature)


class FieldTables:
    """Own device descriptors and the current input buffers they point to."""

    def __init__(self, *, fixed: bool = False) -> None:
        """Initialize empty tables for one operation.

        Args:
            fixed: Bind the original descriptors for the lifetime of a query.
                Steps that refresh their inputs need private writable copies.

        Returns:
            None. The first binding populates each table.
        """
        self._fixed = fixed
        # Private additive Euler steps consume solver diagnostics in local order.
        self.local_solve_codes: dict | None = None
        self.pack_physical_fields: list[Callable] = []
        self.keep_alive: list[Any] = []
        self.tables: dict[Callable, wp.array] = {}
        self.sources: dict[Callable, Data] = {}
        self.projected_inertia: _MechanicsBuffers | None = None
        self.frame_configurations: dict[tuple, wp.array] | None = None

    def bind(self, builder: Callable, source: Data) -> wp.array:
        """Select immutable input descriptors or a private table for updates.

        Args:
            builder: Mechanical or actuator field selector.
            source: Parameters or commands for this rollout.

        Returns:
            Device array of field descriptors in kernel order.
        """
        if self._fixed:
            return builder(source)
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
        if self.projected_inertia is not None:
            self.projected_inertia.dynamics_workspace.projected_configuration.fill_(
                float("nan")
            )
        if self.frame_configurations:
            # A replay may edit physical fields in place without changing q.
            for configuration in self.frame_configurations.values():
                configuration.fill_(float("nan"))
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

    Returns:
        A context yielding launches, clears and copies in submission order.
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

    Returns:
        None. Active bindings hold a reference for replay.
    """
    batch = _current.get()
    if batch is not None:
        batch[1].keep_alive.append(value)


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


class WorldBatch:
    """Schedule an ordered sequence of Warp kernels across worlds on CPU or CUDA.

    On a multithreaded CPU, launch() queues kernels until finish() assigns
    each worker a range of worlds. Each worker runs the kernels in order
    for its range. The caller waits once for all workers.

    On CUDA or a single CPU thread, launch() schedules each kernel over
    all worlds. Recording a Warp tape also uses this path on either device.

    Kernels may read earlier results from the same world. Call finish()
    once per batch before other operations consume those results.

    Attributes:
        runtime: Device, world count and optional CPU worker pool.
        kernels: Kernel arguments queued for the CPU workers.
        after_join: Callbacks that schedule work consuming the batch results.
    """

    def __init__(self, runtime: "ModelRuntime") -> None:
        """Start a batch for the worlds of one runtime.

        Args:
            runtime: Warp runtime that owns the worlds and selects the device.

        Returns:
            None. Launches are added by the caller.
        """
        self.runtime = runtime
        self.kernels: list[tuple[Any, list, list]] = []
        self.after_join: list[Callable[[], None]] = []

    def launch(
        self,
        kernel: Any,
        *,
        inputs: list,
        outputs: list | None = None,
        block_dim: int = 256,
    ) -> None:
        """Queue a kernel for CPU workers or schedule it over all worlds.

        Args:
            kernel: Warp kernel that accepts a world index offset as its first argument.
            inputs: Arguments after the offset. The batch supplies the offset.
            outputs: Optional destination arrays.
            block_dim: Threads per CUDA block. Ignored by CPU workers.

        Returns:
            None. During step preparation, individual launches are recorded
            for replay instead of executing immediately.
        """
        runtime = self.runtime
        if runtime._cpu_pool is not None and runtime.device.runtime.tape is None:
            self.kernels.append((kernel, inputs, outputs or []))
        else:
            launch_worlds(
                runtime,
                kernel,
                runtime.num_worlds,
                inputs=inputs,
                outputs=outputs,
                block_dim=block_dim,
            )

    def finish(self) -> None:
        """Submit queued CPU kernels and schedule the follow-up operations.

        The CPU workers finish before the follow-up operations run. During
        step preparation, these operations are recorded in the same order
        for replay. CUDA relies on stream ordering and needs no host wait.

        Returns:
            None.
        """
        if self.kernels:
            runtime = self.runtime
            retain(self.kernels)
            execute(
                cpu_world_commands(
                    runtime._cpu_pool,
                    runtime.num_threads,
                    runtime.num_worlds,
                    *self.kernels[0],
                    following=self.kernels[1:],
                )
            )

        for command in self.after_join:
            command()


def launch_worlds(
    runtime: "ModelRuntime",
    kernel: Any,
    num_worlds: int,
    *,
    inputs: list,
    outputs: list | None = None,
    block_dim: int = 256,
) -> None:
    """Dispatch a world kernel with a leading row offset.

    Args:
        runtime: Runtime owning the device and any CPU workers.
        kernel: Kernel accepting the first world before its inputs.
        num_worlds: Number of local rows.
        inputs: Kernel arguments following the offset.
        outputs: Independent destinations.
        block_dim: CUDA threads per block.

    Returns:
        None. Parallel CPU execution joins the workers before the next
        command. CUDA launches follow the current stream's ordering.
    """
    if (
        runtime._cpu_pool is not None
        and num_worlds > 1
        and runtime.device.runtime.tape is None
    ):
        retain((inputs, outputs))
        execute(
            cpu_world_commands(
                runtime._cpu_pool,
                runtime.num_threads,
                num_worlds,
                kernel,
                inputs,
                outputs or [],
            )
        )
    else:
        launch(
            kernel,
            num_worlds,
            inputs=[0, *inputs],
            outputs=outputs,
            device=runtime.device,
            block_dim=block_dim,
        )


def current_tables() -> FieldTables:
    """Share parameter descriptors with the surrounding prepared operation.

    Returns:
        Active descriptor storage or local storage for a direct query.
    """
    batch = _current.get()
    return batch[1] if batch is not None else FieldTables()


def execute_if(condition: wp.array, commands: list[Callable]) -> None:
    """Execute a device conditional or the conservative unguarded path.

    Args:
        condition: One integer set when any world may need the solve.
        commands: Prepared launches whose results are unused when inactive.

    Returns:
        None. Never synchronize a CUDA stream to inspect the predicate.
    """

    def dispatch() -> None:
        """Choose the supported execution path at launch or capture time.

        Returns:
            None. Queue the conditional work on this device.
        """
        device = condition.device
        if device.is_cpu or (
            device.is_capturing and (wp.get_cuda_driver_version() or ()) >= (12, 4)
        ):
            wp.capture_if(condition, lambda: run_sequence(commands))
        else:
            run_sequence(commands)

    execute(dispatch)


def repeat_while(
    condition: wp.array, commands: list[Callable], max_iterations: int
) -> None:
    """Repeat preallocated commands while a device flag is set.

    Args:
        condition: Single integer reset by the commands at the iteration limit.
        commands: One correction including the updated convergence check.
        max_iterations: Fixed launch count for streams without conditional capture.

    Returns:
        None. Direct CUDA launches never read the flag on the host.
    """

    body = partial(run_sequence, commands)

    def repeat() -> None:
        """Choose the loop when commands actually run or enter capture.

        Returns:
            None. Submit the loop on this device.
        """
        device = condition.device
        if device.is_cpu or (
            device.is_capturing and (wp.get_cuda_driver_version() or ()) >= (12, 4)
        ):
            wp.capture_while(condition, body)
        else:
            for _ in range(max_iterations):
                body()

    execute(repeat)


def is_preparing() -> bool:
    """Check for an enclosing command sequence.

    Returns:
        True while binding commands to stable input and output storage.
    """
    return _current.get() is not None
