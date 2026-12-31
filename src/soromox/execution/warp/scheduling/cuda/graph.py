"""Replay a validated sequence of bound CUDA operations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import warp as wp

if TYPE_CHECKING:
    from ..binding import BoundOperation


@dataclass(frozen=True)
class CudaGraph:
    """A CUDA graph and its live bindings.

    Args:
        operations: Commands in graph order.
        graph: Native captured graph.
        continue_in_place: Return the entry state after a complete advance.
    """

    operations: tuple[BoundOperation, ...]
    graph: Any
    continue_in_place: bool = False

    def launch(self) -> Any:
        """Validate addresses and submit a single CUDA graph.

        Returns:
            Accepted entry state for consecutive steps or the last destination.
        """
        for op in dict.fromkeys(self.operations):
            op._validate()
        wp.capture_launch(self.graph, stream=self.operations[0]._stream)
        return (
            self.operations[0].inputs[1]
            if self.continue_in_place
            else self.operations[-1].out
        )
