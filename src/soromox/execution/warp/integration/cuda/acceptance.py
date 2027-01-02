"""Batch acceptance of previously constructed CUDA trial states."""

import warp as wp

from ....arrays import State
from ...scheduling.cuda.layout_batches import (
    bind_layout_descriptors,
    can_batch_layouts,
    launch_layout_batch,
)
from ...scheduling.cuda.ranges import locate_work
from ..acceptance import commit_world_state


@wp.struct
class _TrialStateBuffers:
    """State fields in local order with an index into the global status array.

    Unprefixed fields hold the last accepted state, trial fields hold the
    candidate and out fields receive the accepted result. The unused projection
    view has zero width because projection caching is local to a single layout.
    """

    world_ids: wp.array[int]
    projected_configuration: wp.array2d[wp.float64]
    q: wp.array2d[wp.float64]
    v: wp.array2d[wp.float64]
    actuator_state: wp.array2d[wp.float64]
    time: wp.array2d[wp.float64]
    trial_q: wp.array2d[wp.float64]
    trial_v: wp.array2d[wp.float64]
    trial_actuator_state: wp.array2d[wp.float64]
    trial_time: wp.array2d[wp.float64]
    out_q: wp.array2d[wp.float64]
    out_v: wp.array2d[wp.float64]
    out_actuator_state: wp.array2d[wp.float64]
    out_time: wp.array2d[wp.float64]


@wp.kernel(enable_backward=False)
def commit_trial_states_cuda_kernel(
    layout_buffers: wp.array[_TrialStateBuffers],
    ends: wp.array[int],
    status: wp.array[int],
    single_precision: bool,
    validation: wp.array[int],
) -> None:
    """Commit heterogeneous trial states in caller order.

    Args:
        layout_buffers: Local state and rollback buffers.
        ends: Inclusive last world index per layout.
        status: Prior diagnostic codes.
        single_precision: Check for overflow in the public precision.
        validation: Shared validation codes.

    Returns:
        None. Commit or restore every field of each world.
    """
    index, local_world_id = locate_work(ends, wp.tid())
    buffers = layout_buffers[index]
    commit_world_state(
        local_world_id,
        buffers.world_ids,
        status,
        single_precision,
        buffers.projected_configuration,
        buffers.q,
        buffers.v,
        buffers.actuator_state,
        buffers.time,
        buffers.trial_q,
        buffers.trial_v,
        buffers.trial_actuator_state,
        buffers.trial_time,
        buffers.out_q,
        buffers.out_v,
        buffers.out_actuator_state,
        buffers.out_time,
        validation,
    )


def try_commit_trial_states(
    state: State,
    proposal: State,
    out: State,
    world_ids: dict,
    status: wp.array,
    validation: wp.array,
) -> bool:
    """Bind all trial states with no cached projection to a common launch.

    Args:
        state: Last accepted states.
        proposal: Trial states.
        out: Validated output buffers.
        world_ids: Local to global indices by model.
        status: Device diagnostics from prior stages.
        validation: World validation scratch.

    Returns:
        Whether the packed command owns the commit.
    """
    # These descriptors bind only double precision buffers. Public outputs
    # of a different precision use the ordinary typed commit kernel.
    if not can_batch_layouts(state) or any(
        field.dtype != wp.float64
        for source in (proposal, out)
        for field in source._leaves.values()
    ):
        return False
    descriptors = []
    sizes = []
    for model in state.runtime.groups:
        buffers = _TrialStateBuffers()
        buffers.world_ids = world_ids[model]
        for source, prefix in ((state, ""), (proposal, "trial_"), (out, "out_")):
            for key in ("q", "v", "actuator_state", "time"):
                setattr(buffers, prefix + key, source._leaves[model, None, key])
        descriptors.append(buffers)
        sizes.append(buffers.world_ids.size)
    launch_layout_batch(
        commit_trial_states_cuda_kernel,
        bind_layout_descriptors(_TrialStateBuffers, descriptors, state.runtime.device),
        sizes,
        state.runtime.device,
        status,
        state.runtime.dtype == "float32",
        validation,
    )
    return True
