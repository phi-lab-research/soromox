"""Batch velocity and configuration updates across heterogeneous CUDA worlds."""

import warp as wp

from ....actuation.queries import StateDerivative
from ....arrays import State
from ...mechanics.configuration import _RETRACT, apply_configuration_row
from ...scheduling.cuda.layout_batches import (
    bind_layout_descriptors,
    can_batch_layouts,
    launch_layout_batch,
)
from ...scheduling.cuda.ranges import locate_work
from ..acceptance import commit_world_state


@wp.struct
class _PartitionedStepBuffers:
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
def update_velocities_cuda_kernel(
    layout_buffers: wp.array[_PartitionedStepBuffers],
    ends: wp.array[int],
    dt: wp.float64,
) -> None:
    """Advance velocities for all layouts in one launch.

    Args:
        layout_buffers: Layout descriptors.
        ends: Inclusive final velocity entry for each layout.
        dt: Integration step in seconds.

    Returns:
        None. Write velocity and, for additive retractions, configuration and time.
    """
    index, local = locate_work(ends, wp.tid())
    buffers = layout_buffers[index]
    width = buffers.v.shape[1]
    local_world_id = local // width
    col = local % width
    velocity = (
        buffers.v[local_world_id, col] + dt * buffers.acceleration[local_world_id, col]
    )

    buffers.next_v[local_world_id, col] = velocity
    if buffers.next_q.shape[0] > 0:
        buffers.next_q[local_world_id, col] = (
            buffers.q[local_world_id, col] + dt * velocity
        )
        if col == 0:
            buffers.next_time[local_world_id, 0] = buffers.time[local_world_id, 0] + dt


@wp.kernel(enable_backward=False)
def update_configurations_cuda_kernel(
    layout_buffers: wp.array[_PartitionedStepBuffers],
    ends: wp.array[int],
    dt: wp.float64,
) -> None:
    """Retract and advance the clock after velocity updates.

    Args:
        layout_buffers: Layout descriptors.
        ends: Inclusive final world index for each layout.
        dt: Integration step in seconds.

    Returns:
        None. Store one trial configuration and clock per world.
    """
    index, local_world_id = locate_work(ends, wp.tid())
    buffers = layout_buffers[index]
    apply_configuration_row(
        local_world_id,
        buffers.q,
        buffers.next_v,
        _RETRACT,
        buffers.free,
        dt,
        buffers.next_q,
    )
    buffers.next_time[local_world_id, 0] = buffers.time[local_world_id, 0] + dt


def try_fused_euler_step_cuda(
    state: State, updated: State, rate: StateDerivative, dt: float
) -> bool:
    """Fuse velocity and position when each coordinate retracts by addition.

    Args:
        state: Accepted states in the packed step.
        updated: Private trial buffers.
        rate: Coupled state derivative at the start of the step.
        dt: Integration duration.

    Returns:
        Whether one launch produced every trial field. Floating bases,
        zero velocity layouts and actuator memory use the separate updates.
    """
    if not can_batch_layouts(state) or any(
        model.spec.root_joint.kind == "free"
        or not model.num_generalized_velocities
        or state._leaves[model, None, "actuator_state"].size
        for model in state.runtime.groups
    ):
        return False
    return try_launch_partitioned_step(state, updated, rate, dt, combine=True)


def try_launch_partitioned_step(
    state: State,
    updated: State,
    rate: StateDerivative | None,
    dt: float,
    *,
    combine: bool = False,
) -> bool:
    """Bind private rollout buffers before graph capture.

    Args:
        state: Last accepted working state.
        updated: Trial storage shared between kick and drift.
        rate: Coupled rates for the kick, or None for the drift.
        dt: Integration step in seconds.
        combine: Retract additive coordinates in the velocity kernel.

    Returns:
        Whether a packed launch owns this velocity or configuration update.
    """
    run = state.runtime
    if not can_batch_layouts(state):
        return False
    descriptors = []
    sizes = []
    for model in run.groups:
        buffers = _PartitionedStepBuffers()
        buffers.v = state[model].v
        buffers.next_v = updated[model].v
        if rate is None or combine:
            buffers.q = state[model].q
            buffers.time = state._leaves[model, None, "time"]
            buffers.next_q = updated[model].q
            buffers.next_time = updated._leaves[model, None, "time"]
            buffers.free = model.spec.root_joint.kind == "free"
        if rate is None:
            sizes.append(buffers.v.shape[0])
        else:
            buffers.acceleration = rate.v_dot[model]
            sizes.append(buffers.v.size)
        descriptors.append(buffers)
    launch_layout_batch(
        update_configurations_cuda_kernel
        if rate is None
        else update_velocities_cuda_kernel,
        bind_layout_descriptors(
            _PartitionedStepBuffers, descriptors, state.runtime.device
        ),
        sizes,
        run.device,
        wp.float64(dt),
    )
    return True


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
