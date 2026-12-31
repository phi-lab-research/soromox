"""Batch velocity and configuration updates across heterogeneous CUDA worlds."""

import numpy as np
import warp as wp

from ....actuation.queries import StateDerivative
from ....arrays import State
from ...mechanics.configuration import _RETRACT, apply_configuration_row
from ...scheduling import commands as submit
from ...scheduling.cuda.ranges import locate_work


@wp.struct
class _StepGroup:
    """Private double precision integration buffers for one layout.

    Attributes:
        q: Current coordinates.
        v: Current velocity.
        time: World clocks.
        acceleration: Solved accelerations.
        next_q: Trial configuration.
        next_v: Trial velocity.
        next_time: Trial clocks.
        free: Whether retraction includes a floating base quaternion.
    """

    q: wp.array2d[wp.float64]
    v: wp.array2d[wp.float64]
    time: wp.array2d[wp.float64]
    acceleration: wp.array2d[wp.float64]
    next_q: wp.array2d[wp.float64]
    next_v: wp.array2d[wp.float64]
    next_time: wp.array2d[wp.float64]
    free: bool


@wp.kernel(enable_backward=False)
def kick_groups_cuda_kernel(
    groups: wp.array[_StepGroup], ends: wp.array[int], dt: wp.float64
) -> None:
    """Advance velocities for all layouts in one launch.

    Args:
        groups: Layout descriptors.
        ends: Inclusive final velocity entry for each group.
        dt: Integration step in seconds.

    Returns:
        None. Store a single updated velocity component per thread.
    """
    index, local = locate_work(ends, wp.tid())
    group = groups[index]
    width = group.v.shape[1]
    row = local // width
    col = local % width
    group.next_v[row, col] = group.v[row, col] + dt * group.acceleration[row, col]


@wp.kernel(enable_backward=False)
def drift_groups_cuda_kernel(
    groups: wp.array[_StepGroup], ends: wp.array[int], dt: wp.float64
) -> None:
    """Retract and advance the clock after velocity updates.

    Args:
        groups: Layout descriptors.
        ends: Inclusive final world index for each group.
        dt: Integration step in seconds.

    Returns:
        None. Store one trial configuration and clock per world.
    """
    index, row = locate_work(ends, wp.tid())
    group = groups[index]
    apply_configuration_row(
        row, group.q, group.next_v, _RETRACT, group.free, dt, group.next_q
    )
    group.next_time[row, 0] = group.time[row, 0] + dt


def pack_step(
    state: State, updated: State, rate: StateDerivative | None, dt: float
) -> bool:
    """Bind private rollout buffers before graph capture.

    Args:
        state: Last accepted working state.
        updated: Trial storage shared between kick and drift.
        rate: Coupled rates for the kick, or None for the drift.
        dt: Integration step in seconds.

    Returns:
        Whether a packed launch owns this velocity or configuration update.
    """
    run = state.runtime
    if (
        not run.device.is_cuda
        or len(run.groups) < 2
        or not submit.is_preparing()
        or run.device.runtime.tape is not None
        or run.device.is_capturing
        or any(x.dtype != wp.float64 for x in state._leaves.values())
    ):
        return False
    rows = []
    sizes = []
    for model in run.groups:
        row = _StepGroup()
        row.v = state[model].v
        row.next_v = updated[model].v
        if rate is None:
            row.q = state[model].q
            row.time = state._leaves[model, None, "time"]
            row.next_q = updated[model].q
            row.next_time = updated._leaves[model, None, "time"]
            row.free = model.spec.root_joint.kind == "free"
            sizes.append(row.v.shape[0])
        else:
            row.acceleration = rate.v_dot[model]
            sizes.append(row.v.size)
        rows.append(row)
    if sum(sizes):
        table = wp.array(rows, dtype=_StepGroup, device=run.device)
        ends = wp.array(np.cumsum(sizes) - 1, dtype=int, device=run.device)
        submit.launch(
            drift_groups_cuda_kernel if rate is None else kick_groups_cuda_kernel,
            sum(sizes),
            inputs=[table, ends, wp.float64(dt)],
            device=run.device,
        )
    return True
