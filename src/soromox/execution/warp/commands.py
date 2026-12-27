"""Prepare native Warp operations with stable array arguments for fixed steps."""

from collections.abc import Callable, Iterator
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
