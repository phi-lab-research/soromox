"""Reuse Warp launches for standalone queries with caller-owned buffers."""

from collections.abc import Callable, Iterable
from typing import Any
from weakref import WeakKeyDictionary

import warp as wp

from ...arrays import Parameters
from . import commands, run_sequence
from .cuda.streams import current_stream

# A capture may outlive the thread's last binding. In particular, field
# descriptors contain raw pointers that Warp cannot trace back to Parameters.
_graph_owners: WeakKeyDictionary = WeakKeyDictionary()


def retain_for_capture(device: wp.Device, *owners: Any) -> None:
    """Keep query storage alive until the enclosing Warp graph is released.

    Args:
        device: Device recording the operations.
        owners: Buffers or bindings referenced indirectly by graph nodes.

    Returns:
        None. Eager calls retain no additional references.
    """
    # Warp registers CUDA graphs per stream and CPU graphs on the APIC recorder.
    graph = (
        device.captures.get(device.stream)
        if device.is_cuda
        else device.runtime._apic_graph
    )
    if graph is not None and graph.device == device:
        _graph_owners.setdefault(graph, []).extend(owners)


def can_reuse_commands(device: wp.Device, *, out: Any, status: Any) -> bool:
    """Check whether a standalone query can reuse native launch commands.

    Args:
        device: Device selected for this query.
        out: Caller-supplied result storage, if any.
        status: Caller-supplied diagnostic storage, if any.

    Returns:
        True for stable native destinations outside tape and step recording.
        A tape needs ordinary launches, and a step collects its own commands.
    """
    return (
        out is not None
        and status is not None
        and device.runtime.tape is None
        and not commands.is_preparing()
    )


class QueryCommands:
    """Keep one query binding per calling thread.

    Attributes:
        workspace: Scratch storage referenced by the recorded kernels.
        params: Owner of the fixed field views, including shared world rows.
    """

    def __init__(
        self,
        workspace: Any,
        params: Parameters,
        signature: tuple,
        launch: Callable[[], None],
    ) -> None:
        """Collect the launches for one ordered set of operands.

        Args:
            workspace: Query workspace.
            params: Physical inputs referenced by the field descriptors.
            signature: Storage signature of the remaining operands.
            launch: Function submitting the complete query.

        Returns:
            None. Stores the recorded calls for replay.
        """
        self.stream = current_stream(params.runtime.device)
        self.workspace = workspace
        self.params = params
        self._signature = signature
        self._tables = commands.FieldTables(fixed=True)
        with commands.prepare(self._tables) as self._calls:
            launch()

    def replay(self) -> None:
        """Submit the query and retain the binding for any enclosing graph.

        Returns:
            None. The launches write to the original output and status arrays.
        """
        device = self.params.runtime.device
        if device.is_capturing:
            retain_for_capture(device, self)
        run_sequence(self._calls)


def bind_query(
    previous: QueryCommands | None,
    workspace: Any,
    params: Parameters,
    buffers: Iterable[wp.array],
    launch: Callable[[], None],
) -> QueryCommands:
    """Reuse a binding when every launch still addresses the same storage.

    Args:
        previous: Most recent binding for this thread and query.
        workspace: Storage for intermediates and model-specific layouts.
        params: Parameter replacement creates a new owner. In-place edits
            remain visible through the original field descriptors.
        buffers: State, optional loads, outputs and diagnostics in kernel order.
        launch: Function collecting commands on a cache miss.

    Returns:
        A binding with fixed descriptors, safe to share with a captured graph.
    """
    buffers = (*params._leaves.values(), *buffers)
    signature = commands.buffer_signature(buffers)
    if (
        previous is not None
        and previous.stream == current_stream(params.runtime.device)
        and previous.workspace is workspace
        and previous.params is params
        and previous._signature == signature
    ):
        return previous
    return QueryCommands(workspace, params, signature, launch)
