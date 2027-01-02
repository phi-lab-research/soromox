"""Stable input and output views for a prepared CUDA integration stage."""

from typing import Any

import warp as wp

from ....arrays import State
from ....status import StatusCode
from ...scheduling.cuda.ranges import aligned_thread_count, lanes_per_world
from ..acceptance import _copy_state_field, is_finite_state_value

_INVALID_INPUT = wp.constant(int(StatusCode.INVALID_INPUT))


@wp.struct
class StateUpdate:
    """Read the accepted state and write a private trial or endpoint.

    Attributes:
        q: Accepted coordinates in local world order.
        v: Accepted generalized velocities.
        actuator_state: Accepted continuous actuator state.
        time: Accepted world clocks.
        next_q: Output coordinates.
        next_v: Output generalized velocities.
        next_actuator_state: Output continuous actuator state.
        next_time: Output world clocks.
        lanes_per_world: Number of threads cooperating on one world.
        has_free_root: Whether the root configuration includes a quaternion.
        world_ids: Local to global row indices for endpoint diagnostics.
    """

    q: wp.array2d[wp.float64]
    v: wp.array2d[wp.float64]
    actuator_state: wp.array2d[wp.float64]
    time: wp.array2d[wp.float64]
    next_q: wp.array2d[wp.float64]
    next_v: wp.array2d[wp.float64]
    next_actuator_state: wp.array2d[wp.float64]
    next_time: wp.array2d[wp.float64]
    lanes_per_world: int
    has_free_root: bool
    world_ids: wp.array[int]


def bind_state_update(
    state: State, out: State, model: Any, world_ids: dict | None
) -> StateUpdate:
    """Bind the input and output fields of one layout.

    Args:
        state: State at the start of the interval.
        out: Independent working destination.
        model: Layout owner.
        world_ids: Global rows by model for final acceptance.

    Returns:
        Views retained with the prepared commands.
    """
    fields = StateUpdate()
    for name in ("q", "v", "actuator_state", "time"):
        key = model, None, name
        setattr(fields, name, state._leaves[key])
        setattr(fields, "next_" + name, out._leaves[key])
    fields.has_free_root = model.spec.root_joint.kind == "free"
    # One thread must normalize or retract the complete quaternion.
    fields.lanes_per_world = (
        1
        if fields.has_free_root
        else lanes_per_world(max(fields.q.shape[1], fields.actuator_state.shape[1]))
    )
    if world_ids is not None:
        fields.world_ids = world_ids[model]
    return fields


def rate_field(values: Any, model: Any) -> wp.array:
    """Resolve a derivative field without copying its storage.

    Args:
        values: Single array or model indexed arrays.
        model: Owner of the requested derivative.

    Returns:
        Derivative rows in local world order.
    """
    return values[model] if isinstance(values, dict) else values


@wp.func
def finish_state_update(
    fields: StateUpdate,
    local_world: int,
    fields_valid: bool,
    single_precision: bool,
    status_codes: wp.array[int],
    failed_operations: wp.array[int],
    step_operation_id: int,
) -> None:
    """Accept all fields together and preserve the first error in each world.

    Args:
        fields: Accepted values and independent endpoint buffers.
        local_world: Row within this model layout.
        fields_valid: Whether coordinates, velocities and actuator state are representable.
        single_precision: Check the public clock precision as well.
        status_codes: Accumulated errors in caller order.
        failed_operations: First failing operation for each world.
        step_operation_id: Identifier for an invalid endpoint.

    Returns:
        None. Restore every field on failure.
    """
    world = fields.world_ids[local_world]
    if status_codes[world] == 0:
        if fields_valid and is_finite_state_value(
            fields.next_time[local_world, 0], single_precision
        ):
            return
        status_codes[world] = _INVALID_INPUT
        failed_operations[world] = step_operation_id
    _copy_state_field(fields.q, fields.next_q, local_world)
    _copy_state_field(fields.v, fields.next_v, local_world)
    _copy_state_field(fields.actuator_state, fields.next_actuator_state, local_world)
    _copy_state_field(fields.time, fields.next_time, local_world)


def state_update_thread_count(fields: StateUpdate) -> int:
    """Keep each world's lanes in the same CUDA warp.

    Args:
        fields: Local state views and lane count.

    Returns:
        Number of threads including final alignment padding.
    """
    return aligned_thread_count(fields.time.shape[0], fields.lanes_per_world)


@wp.func_native("""
#ifdef __CUDA_ARCH__
const unsigned mask = (0xffffffffu >> (32 - lanes_per_world)) << ((threadIdx.x & 31) - lane);
__syncwarp(mask);
return __all_sync(mask,valid);
#else
return valid;
#endif
""")
def all_fields_valid(lanes_per_world: int, lane: int, valid: int) -> int:
    """Complete writes before the first lane accepts or restores the world.

    Args:
        lanes_per_world: Power of two threads assigned to this world.
        lane: Local coordinate thread.
        valid: Whether this thread produced representable entries.

    Returns:
        One if every lane succeeded.
    """
    ...
