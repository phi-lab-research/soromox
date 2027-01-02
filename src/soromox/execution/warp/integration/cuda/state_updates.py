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

    Coordinates, velocities, continuous actuator memory and clocks use local
    rows. Only an endpoint needs the map to global diagnostics.
    """

    q: wp.array2d[wp.float64]
    v: wp.array2d[wp.float64]
    actuator_state: wp.array2d[wp.float64]
    time: wp.array2d[wp.float64]
    next_q: wp.array2d[wp.float64]
    next_v: wp.array2d[wp.float64]
    next_actuator_state: wp.array2d[wp.float64]
    next_time: wp.array2d[wp.float64]
    lanes: int
    free: bool
    world_ids: wp.array[int]


def bind_update(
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
    fields.free = model.spec.root_joint.kind == "free"
    # One thread must normalize or retract the complete quaternion.
    fields.lanes = (
        1
        if fields.free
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
def finish_update(
    fields: StateUpdate,
    row: int,
    valid: bool,
    single_precision: bool,
    codes: wp.array[int],
    operations: wp.array[int],
    step_id: int,
) -> None:
    """Accept all fields together and preserve the first error in each world.

    Args:
        fields: Accepted values and independent endpoint buffers.
        row: Local world.
        valid: Whether configuration, velocities and memory are representable.
        single_precision: Check the public clock precision as well.
        codes: Accumulated errors in caller order.
        operations: First failing operation for each world.
        step_id: Identifier for an invalid endpoint.

    Returns:
        None. Restore every field on failure.
    """
    world = fields.world_ids[row]
    if codes[world] == 0:
        if valid and is_finite_state_value(fields.next_time[row, 0], single_precision):
            return
        codes[world] = _INVALID_INPUT
        operations[world] = step_id
    _copy_state_field(fields.q, fields.next_q, row)
    _copy_state_field(fields.v, fields.next_v, row)
    _copy_state_field(fields.actuator_state, fields.next_actuator_state, row)
    _copy_state_field(fields.time, fields.next_time, row)


def update_threads(fields: StateUpdate) -> int:
    """Keep each world's lanes in the same CUDA warp.

    Args:
        fields: Local state views and lane count.

    Returns:
        Number of threads including final alignment padding.
    """
    return aligned_thread_count(fields.time.shape[0], fields.lanes)


@wp.func_native("""
#ifdef __CUDA_ARCH__
const unsigned mask = (0xffffffffu >> (32 - lanes)) << ((threadIdx.x & 31) - lane);
__syncwarp(mask);
return __all_sync(mask,valid);
#else
return valid;
#endif
""")
def all_fields_valid(lanes: int, lane: int, valid: int) -> int:
    """Complete writes before the first lane accepts or restores the world.

    Args:
        lanes: Power of two threads assigned to this world.
        lane: Local coordinate thread.
        valid: Whether this thread produced representable entries.

    Returns:
        One if every lane succeeded.
    """
    ...
