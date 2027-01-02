"""Batch velocity and configuration updates across heterogeneous CUDA worlds."""

from collections.abc import Callable
from functools import partial

import warp as wp

from ....actuation.queries import StateDerivative
from ....arrays import State
from ....integration.partitioned import LinearlyImplicitEuler, SemiImplicitEuler
from ....integration.protocols import StepOperator
from ....status import OPERATION_IDS, StatusCode
from ...mechanics.configuration import _RETRACT, apply_configuration_row
from ...scheduling import commands as submit
from ...scheduling.cuda.layout_batches import (
    bind_layout_descriptors,
    can_batch_layouts,
    launch_layout_batch,
)
from ...scheduling.cuda.ranges import locate_work
from ...status import WarpStatus
from ..acceptance import commit_world_state, is_finite_state_value

_INVALID_INPUT = wp.constant(int(StatusCode.INVALID_INPUT))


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
        world_ids: Caller rows for an additive Euler commit.
        solve_codes: Optional local solver diagnostics before validation.
    """

    q: wp.array2d[wp.float64]
    v: wp.array2d[wp.float64]
    time: wp.array2d[wp.float64]
    acceleration: wp.array2d[wp.float64]
    next_q: wp.array2d[wp.float64]
    next_v: wp.array2d[wp.float64]
    next_time: wp.array2d[wp.float64]
    free: bool
    world_ids: wp.array[int]
    solve_codes: wp.array[int]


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


def _supports_additive_update(state: State) -> bool:
    """Check every motion before using direct componentwise integration.

    Args:
        state: Working state grouped by model.

    Returns:
        True when every velocity updates one coordinate by addition and
        there are no actuator states to integrate.
    """
    additive = ("fixed", "revolute", "prismatic", "screw", "compound", "planar")
    return all(
        state[model].q.shape[1] == state[model].v.shape[1] > 0
        and not state._leaves[model, None, "actuator_state"].size
        and all(joint.kind in additive for joint in model.spec.joints)
        for model in state.runtime.groups
    )


def bind_fused_step(
    operator: StepOperator, state: State, world_ids: dict
) -> Callable | None:
    """Bind a CUDA update that can validate and commit directly from stage rates.

    Args:
        operator: Fixed step method used by the rollout.
        state: Private accepted state in the mechanics workspace precision.
        world_ids: Caller indices for each layout.

    Returns:
        A complete step for the two methods that drift with the updated
        velocity. Other methods use their own proposals and the shared
        trial state commit, even when they evaluate only one rate.
    """
    run = state.runtime
    if (
        type(operator) in (SemiImplicitEuler, LinearlyImplicitEuler)
        and run.device.is_cuda
        and len(run.groups) > 1
        and not run.has_constraints
        and run.device.runtime.tape is None
        and not run.device.is_capturing
        and _supports_additive_update(state)
    ):
        return partial(_advance_partitioned_euler, world_ids=world_ids)
    return None


@wp.kernel(enable_backward=False)
def commit_euler_cuda_kernel(
    layouts: wp.array[_PartitionedStepBuffers],
    ends: wp.array[int],
    dt: wp.float64,
    single_precision: bool,
    codes: wp.array[int],
    operations: wp.array[int],
    dynamics_id: int,
    step_id: int,
) -> None:
    """Integrate and validate one additive world, preserving its first failure.

    Args:
        layouts: Solver outputs and alternating private state buffers.
        ends: Inclusive world bounds per layout.
        dt: Integration interval in seconds.
        single_precision: Check that the public state fits in float32.
        codes: Sticky failure codes in caller order.
        operations: First failed query per world.
        dynamics_id: Forward dynamics operation identifier.
        step_id: Integration operation identifier.

    Returns:
        None. Publish a complete update or restore the previous world.
    """
    index, row = locate_work(ends, wp.tid())
    buffers = layouts[index]
    world = buffers.world_ids[row]
    code = codes[world]
    if code == 0 and buffers.solve_codes.shape[0] > 0:
        code = buffers.solve_codes[row]
        if code != 0:
            codes[world] = code
            operations[world] = dynamics_id
    if code == 0:
        time = buffers.time[row, 0] + dt
        valid = is_finite_state_value(time, single_precision)
        for col in range(buffers.v.shape[1]):
            velocity = buffers.v[row, col] + dt * buffers.acceleration[row, col]
            position = buffers.q[row, col] + dt * velocity
            buffers.next_v[row, col] = velocity
            buffers.next_q[row, col] = position
            valid = (
                valid
                and is_finite_state_value(position, single_precision)
                and is_finite_state_value(velocity, single_precision)
            )
        if valid:
            buffers.next_time[row, 0] = time
            return
        codes[world] = _INVALID_INPUT
        operations[world] = step_id
    for col in range(buffers.v.shape[1]):
        buffers.next_q[row, col] = buffers.q[row, col]
        buffers.next_v[row, col] = buffers.v[row, col]
    buffers.next_time[row, 0] = buffers.time[row, 0]


def _advance_partitioned_euler(
    state: State,
    dt: float,
    *,
    rates: Callable[[State, int], StateDerivative],
    status: WarpStatus,
    out: State,
    world_ids: dict,
) -> tuple[State, WarpStatus]:
    """Evaluate one rate and commit the velocity update and drift together.

    Args:
        state: Last accepted working state.
        dt: Integration interval in seconds.
        rates: Evaluate a coupled derivative in the selected stage slot.
        status: Accumulated diagnostics, already reset at rollout entry.
        out: Independent working state for the next step.
        world_ids: Caller indices for each layout.

    Returns:
        Accepted working state and sticky diagnostics.
    """
    run = state.runtime
    local_codes = submit.current_tables().local_solve_codes = {}
    rate = rates(state, 0)
    descriptors = []
    for model in run.groups:
        buffers = _PartitionedStepBuffers()
        buffers.q = state[model].q
        buffers.v = state[model].v
        buffers.time = state._leaves[model, None, "time"]
        buffers.acceleration = rate.v_dot[model]
        buffers.next_q = out[model].q
        buffers.next_v = out[model].v
        buffers.next_time = out._leaves[model, None, "time"]
        buffers.world_ids = world_ids[model]
        if model in local_codes:
            buffers.solve_codes = local_codes[model]
        descriptors.append(buffers)
    launch_layout_batch(
        commit_euler_cuda_kernel,
        bind_layout_descriptors(_PartitionedStepBuffers, descriptors, run.device),
        [row.world_ids.size for row in descriptors],
        run.device,
        wp.float64(dt),
        run.dtype == "float32",
        status.code,
        status.operation,
        OPERATION_IDS["forward_dynamics"],
        OPERATION_IDS["fixed_step"],
    )
    return out, status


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
    if not can_batch_layouts(state) or not _supports_additive_update(state):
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
