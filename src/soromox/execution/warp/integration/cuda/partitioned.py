"""Partitioned velocity and configuration updates across CUDA worlds."""

from collections.abc import Callable

import warp as wp

from ....actuation.queries import StateDerivative
from ....arrays import State
from ....status import OPERATION_IDS
from ...mechanics.configuration import _RETRACT, apply_configuration_row
from ...scheduling import commands as submit
from ...scheduling.cuda.layout_batches import (
    bind_layout_descriptors,
    can_batch_layouts,
    launch_layout_batch,
)
from ...scheduling.cuda.ranges import locate_work
from ...status import WarpStatus
from ..acceptance import _state_field_is_finite, is_finite_state_value
from .state_updates import (
    StateUpdate,
    all_fields_valid,
    bind_state_update,
    finish_state_update,
    rate_field,
    state_update_thread_count,
)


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


@wp.struct
class _EulerUpdate:
    """Endpoint views, initial rates and optional deferred solve diagnostics."""

    fields: StateUpdate
    acceleration: wp.array2d[wp.float64]
    actuator_rate: wp.array2d[wp.float64]
    solve_codes: wp.array[int]


@wp.kernel(enable_backward=False)
def commit_euler_cuda_kernel(
    state_layouts: wp.array[_EulerUpdate],
    work_ends: wp.array[int],
    dt: wp.float64,
    single_precision: bool,
    status_codes: wp.array[int],
    failed_operations: wp.array[int],
    dynamics_operation_id: int,
    step_operation_id: int,
) -> None:
    """Integrate and validate one world, preserving its first failure.

    Args:
        state_layouts: Solver outputs and alternating private state buffers.
        work_ends: Inclusive final thread index per layout, including padding.
        dt: Integration interval in seconds.
        single_precision: Check that the public state fits in float32.
        status_codes: First failure codes in caller order.
        failed_operations: First failed query per world.
        dynamics_operation_id: Forward dynamics operation identifier.
        step_operation_id: Integration operation identifier.

    Returns:
        None. Publish a complete update or restore the previous world.
    """
    layout_index, local_thread = locate_work(work_ends, wp.tid())
    buffers = state_layouts[layout_index]
    fields = buffers.fields
    local_world = local_thread // fields.lanes_per_world
    lane = local_thread % fields.lanes_per_world
    if local_world >= fields.time.shape[0]:
        return
    world = fields.world_ids[local_world]
    code = status_codes[world]
    if code == 0 and buffers.solve_codes.shape[0] > 0:
        code = buffers.solve_codes[local_world]
    valid = code == 0
    if code == 0:
        if lane == 0:
            fields.next_time[local_world, 0] = fields.time[local_world, 0] + dt
        for col in range(lane, fields.v.shape[1], fields.lanes_per_world):
            velocity = (
                fields.v[local_world, col] + dt * buffers.acceleration[local_world, col]
            )
            fields.next_v[local_world, col] = velocity
            valid = valid and is_finite_state_value(velocity, single_precision)
            if not fields.has_free_root:
                position = fields.q[local_world, col] + dt * velocity
                fields.next_q[local_world, col] = position
                valid = valid and is_finite_state_value(position, single_precision)
        if fields.has_free_root:
            apply_configuration_row(
                local_world, fields.q, fields.next_v, _RETRACT, True, dt, fields.next_q
            )
            valid = valid and _state_field_is_finite(
                fields.next_q, local_world, single_precision
            )
        for col in range(lane, fields.actuator_state.shape[1], fields.lanes_per_world):
            value = (
                fields.actuator_state[local_world, col]
                + dt * buffers.actuator_rate[local_world, col]
            )
            fields.next_actuator_state[local_world, col] = value
            valid = valid and is_finite_state_value(value, single_precision)
    accepted = all_fields_valid(fields.lanes_per_world, lane, int(valid))
    if lane == 0:
        if code != 0 and status_codes[world] == 0:
            status_codes[world] = code
            failed_operations[world] = dynamics_operation_id
        finish_state_update(
            fields,
            local_world,
            accepted != 0,
            single_precision,
            status_codes,
            failed_operations,
            step_operation_id,
        )


def advance_partitioned_cuda(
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
        buffers = _EulerUpdate()
        buffers.fields = bind_state_update(state, out, model, world_ids)
        buffers.acceleration = rate_field(rate.v_dot, model)
        if buffers.fields.actuator_state.size:
            buffers.actuator_rate = rate_field(rate.actuator_state_dot, model)
        if model in local_codes:
            buffers.solve_codes = local_codes[model]
        descriptors.append(buffers)
    launch_layout_batch(
        commit_euler_cuda_kernel,
        bind_layout_descriptors(_EulerUpdate, descriptors, run.device),
        [state_update_thread_count(row.fields) for row in descriptors],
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
