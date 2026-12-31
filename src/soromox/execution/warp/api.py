"""Native device contract for downstream mechanics solvers.

The runtime owns the layouts. Callers own parameters, state, results and any
explicit workspace. Reuse workspace sequentially on the same device stream.
Each evaluation refreshes physical fields from the supplied operands.
"""

import warp as wp

from ..integration.fixed import FixedStepIntegrator
from ..queries import UnsupportedQueryError
from .fields import describe_fields
from .mechanics.workspace import (
    Layout,
    Workspace,
    allocate_output,
    allocate_workspace,
    layouts,
)
from .model_replacement import _move_kernel
from .scheduling.binding import BoundOperation, bind
from .scheduling.cuda.graph import CudaGraph

__all__ = [
    "BoundOperation",
    "CudaGraph",
    "Layout",
    "Workspace",
    "allocate_output",
    "allocate_workspace",
    "layouts",
    "warmup_kernels",
]


def warmup_kernels(integrator: FixedStepIntegrator) -> None:
    """Compile a representative Warp step and the replacement row transfer.

    Use one representative runtime for each required solver, precision and
    kernel family. Include a packed batch when using heterogeneous layouts.
    This executes a step from model defaults in private storage. It can raise
    a numerical error if those defaults are invalid.

    Args:
        integrator: Fixed step integrator prepared on the target Warp device.

    Returns:
        None. Wait for warmup to finish without capturing a CUDA graph.
    """
    run = integrator.runtime
    run._check_live()
    if run.backend != "warp":
        raise UnsupportedQueryError("Kernel warmup requires Warp")
    if run.device.is_capturing or run.device.runtime.tape is not None:
        raise RuntimeError("Warm up before capture or recording")
    state = run.allocate_state()
    out = run.allocate_state()
    operation = bind(
        integrator, run.parameters(), state, run.control(), out, run.status()
    )
    operation.warmup()
    model = run.models[0]
    wp.launch(
        _move_kernel,
        dim=(1, 1),
        inputs=[
            describe_fields(run, (state[model].time,)),
            describe_fields(run, (out[model].time,)),
            wp.zeros(1, dtype=int, device=run.device),
        ],
        device=run.device,
    )
    if run.device.is_cuda:
        wp.synchronize_stream(wp.get_stream(run.device))
