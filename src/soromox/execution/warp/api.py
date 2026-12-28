"""Native device contract for downstream mechanics solvers.

The runtime owns the layouts. Callers own parameters, state, results and any
explicit workspace. Reuse workspace sequentially on the same device stream.
Each evaluation refreshes physical fields from the supplied operands.
"""

from .capture import BoundOperation, CudaGraph
from .mechanics.workspace import (
    Layout,
    Workspace,
    allocate_output,
    allocate_workspace,
    layouts,
)

__all__ = [
    "BoundOperation",
    "CudaGraph",
    "Layout",
    "Workspace",
    "allocate_output",
    "allocate_workspace",
    "layouts",
]
