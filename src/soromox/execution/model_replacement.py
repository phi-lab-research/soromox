"""Results of replacing the models assigned to selected worlds."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .arrays import Control, Parameters, State

if TYPE_CHECKING:
    from .runtime import ModelRuntime
    from .warp.scheduling.cuda.graph import CudaGraph


@dataclass(frozen=True, slots=True)
class ModelReplacementStats:
    """Snapshot of operand storage and workspace reuse at commit time.

    Attributes:
        changed_worlds: Global IDs of worlds assigned a model, in ascending order.
        affected_groups: Global IDs in each rebuilt model group.
        retained_fields: Fields kept without writing their buffers.
        reused_fields: Fields written into existing allocations.
        new_fields: Fields backed by new allocations.
        capacity_overflows: Existing fields that needed more rows.
        reused_workspaces: Mechanical workspaces transferred to the new runtime.
        discarded_workspaces: Examined workspaces that could not transfer.
        storage_bytes: Total capacity of the returned operand arrays in bytes.
        allocated_bytes: Capacity of newly allocated output fields in bytes.
        staging_bytes: Bytes for staged writes and rollback copies.
    """

    changed_worlds: tuple[int, ...]
    affected_groups: tuple[tuple[int, ...], ...]
    retained_fields: int
    reused_fields: int
    new_fields: int
    capacity_overflows: int
    reused_workspaces: int
    discarded_workspaces: int
    storage_bytes: int
    allocated_bytes: int
    staging_bytes: int


@dataclass(frozen=True, slots=True)
class ModelReplacementResult:
    """Runtime and operands to use after a successful model replacement.

    Attributes:
        runtime: New runtime in the original world order.
        params: Physical parameters including defaults for the selected worlds.
        state: Accepted states with new rows initialized at time zero.
        control: Commands with defaults for the selected worlds.
        stats: Immutable storage and reuse counts for this replacement.
    """

    runtime: ModelRuntime
    params: Parameters
    state: State
    control: Control
    stats: ModelReplacementStats
    _rebind: Callable[[CudaGraph], CudaGraph] | None = field(
        default=None, repr=False, compare=False
    )

    def can_rebind_graph(self, graph: CudaGraph) -> bool:
        """Check whether a captured step sequence can run on the new buffers.

        Args:
            graph: CUDA graph from the original runtime.

        Returns:
            True if the graph can be rebound on the current stream.
        """
        try:
            self.rebind_graph(graph)
        except (ValueError, RuntimeError):
            return False
        return True

    def rebind_graph(self, graph: CudaGraph) -> CudaGraph:
        """Reuse a captured step sequence on the replacement runtime.

        Args:
            graph: CUDA graph bound to the supplied parameters, entry state and control.

        Returns:
            A new binding of the same native graph and diagnostic storage.

        Raises:
            ValueError: If the graph, operands or layouts are incompatible.
            RuntimeError: If the result is retired or storage or stream changed.
        """
        self.runtime._check_live()
        if self._rebind is None:
            raise ValueError("This replacement requires a new graph")
        return self._rebind(graph)
