"""Validate and commit a complete world state or roll back all its fields."""

from typing import Any

import warp as wp


@wp.func
def is_finite_state_value(value: wp.float64, single_precision: bool) -> bool:
    """Check a candidate value in working and public precision.

    Args:
        value: Continuous state component.
        single_precision: Require a finite float32 representation.

    Returns:
        Whether the component can be committed.
    """
    return wp.isfinite(value) and (
        not single_precision or wp.isfinite(wp.float32(value))
    )


@wp.func
def _state_field_is_finite(
    values: wp.array2d[Any], local_world_id: int, single_precision: bool
) -> bool:
    """Check one continuous field before accepting the proposal.

    Args:
        values: Proposed state field.
        local_world_id: Model-local world index.
        single_precision: Require the result to fit in the public float32 state.

    Returns:
        Whether all entries are finite.
    """
    for column in range(values.shape[1]):  # noqa: SIM110 - Warp requires an explicit device loop.
        if not is_finite_state_value(
            wp.float64(values[local_world_id, column]), single_precision
        ):
            return False
    return True


@wp.func
def _copy_state_field(
    values: wp.array2d[Any], out: wp.array2d[Any], local_world_id: int
) -> None:
    """Copy one complete field for an accepted or rolled back world.

    Args:
        values: Selected field.
        out: Independent destination.
        local_world_id: Model-local world index.

    Returns:
        None. Copy every component into the destination world.
    """
    for column in range(values.shape[1]):
        out[local_world_id, column] = type(out[local_world_id, column])(
            values[local_world_id, column]
        )


@wp.func
def commit_world_state(
    local_world_id: int,
    world_ids: wp.array[int],
    status_codes: wp.array[int],
    single_precision: bool,
    projected_configuration: wp.array2d[wp.float64],
    q: wp.array2d[Any],
    v: wp.array2d[Any],
    actuator_state: wp.array2d[Any],
    time: wp.array2d[Any],
    trial_q: wp.array2d[Any],
    trial_v: wp.array2d[Any],
    trial_actuator_state: wp.array2d[Any],
    trial_time: wp.array2d[Any],
    out_q: wp.array2d[Any],
    out_v: wp.array2d[Any],
    out_actuator_state: wp.array2d[Any],
    out_time: wp.array2d[Any],
    validation_codes: wp.array[int],
) -> None:
    """Check the complete proposal and commit one world atomically.

    Args:
        local_world_id: World index within this layout.
        world_ids: Local to global world index map.
        status_codes: Earlier failures in global order.
        single_precision: Reject values that would overflow the public state.
        projected_configuration: Optional keys for the next physical inertia lookup.
        q: Last accepted configuration.
        v: Last accepted velocity.
        actuator_state: Last accepted actuator values.
        time: Last accepted clock.
        trial_q: Proposed configuration.
        trial_v: Proposed velocity.
        trial_actuator_state: Proposed actuator values.
        trial_time: Proposed clock.
        out_q: Next configuration.
        out_v: Next velocity.
        out_actuator_state: Next actuator values.
        out_time: Next clock.
        validation_codes: Validation results in global order.

    Returns:
        None. Restore the last accepted fields on failure.
    """
    world = world_ids[local_world_id]
    valid = (
        _state_field_is_finite(trial_q, local_world_id, single_precision)
        and _state_field_is_finite(trial_v, local_world_id, single_precision)
        and _state_field_is_finite(
            trial_actuator_state, local_world_id, single_precision
        )
        and _state_field_is_finite(trial_time, local_world_id, single_precision)
    )
    validation_codes[world] = wp.where(valid, 0, 1)
    if valid and status_codes[world] == 0:
        _copy_state_field(trial_q, out_q, local_world_id)
        _copy_state_field(trial_v, out_v, local_world_id)
        _copy_state_field(trial_actuator_state, out_actuator_state, local_world_id)
        _copy_state_field(trial_time, out_time, local_world_id)
    else:
        # Projection published the trial configuration before validation.
        # Use the same invalid key as a consumed entry, only for this world.
        if projected_configuration.shape[1] > 0:
            projected_configuration[local_world_id, 0] = wp.float64(wp.nan)
        _copy_state_field(q, out_q, local_world_id)
        _copy_state_field(v, out_v, local_world_id)
        _copy_state_field(actuator_state, out_actuator_state, local_world_id)
        _copy_state_field(time, out_time, local_world_id)


@wp.kernel
def commit_trial_state_kernel(
    world_ids: wp.array[int],
    status_codes: wp.array[int],
    single_precision: bool,
    projected_configuration: wp.array2d[wp.float64],
    q: wp.array2d[Any],
    v: wp.array2d[Any],
    actuator_state: wp.array2d[Any],
    time: wp.array2d[Any],
    trial_q: wp.array2d[Any],
    trial_v: wp.array2d[Any],
    trial_actuator_state: wp.array2d[Any],
    trial_time: wp.array2d[Any],
    out_q: wp.array2d[Any],
    out_v: wp.array2d[Any],
    out_actuator_state: wp.array2d[Any],
    out_time: wp.array2d[Any],
    validation_codes: wp.array[int],
) -> None:
    """Check the complete proposal and commit one world atomically.

    Args:
        world_ids: Local to global world index map.
        status_codes: Earlier failures in global order.
        single_precision: Reject values that would overflow the public state.
        projected_configuration: Optional keys for the next physical inertia lookup.
        q: Last accepted configuration.
        v: Last accepted velocity.
        actuator_state: Last accepted actuator values.
        time: Last accepted clock.
        trial_q: Proposed configuration.
        trial_v: Proposed velocity.
        trial_actuator_state: Proposed actuator values.
        trial_time: Proposed clock.
        out_q: Next configuration.
        out_v: Next velocity.
        out_actuator_state: Next actuator values.
        out_time: Next clock.
        validation_codes: Validation results in global order.

    Returns:
        None. Commit or restore one world per thread.
    """
    commit_world_state(
        wp.tid(),
        world_ids,
        status_codes,
        single_precision,
        projected_configuration,
        q,
        v,
        actuator_state,
        time,
        trial_q,
        trial_v,
        trial_actuator_state,
        trial_time,
        out_q,
        out_v,
        out_actuator_state,
        out_time,
        validation_codes,
    )
