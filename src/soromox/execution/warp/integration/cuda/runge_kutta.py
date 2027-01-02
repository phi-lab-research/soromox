"""Combine explicit stage rates across CUDA layouts in one launch per stage."""

from collections.abc import Callable

import warp as wp

from ....actuation.queries import StateDerivative
from ....arrays import State
from ....integration.runge_kutta import RK4_WEIGHTS, ExplicitRungeKutta
from ....status import OPERATION_IDS
from ...mechanics.configuration import _NORMALIZE, apply_configuration_row
from ...scheduling.cuda.layout_batches import (
    bind_layout_descriptors,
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
class _WeightedRate:
    """One field of a stage rate and its scaled tableau coefficient."""

    values: wp.array2d[wp.float64]
    scale: wp.float64


@wp.func
def _apply_stage_rates_to_field(
    initial_field: wp.array2d[wp.float64],
    output_field: wp.array2d[wp.float64],
    local_world: int,
    weighted_rates: wp.array[_WeightedRate],
    rate_offset: int,
    num_rates: int,
    use_classical_rk4: bool,
    dt: wp.float64,
    lane: int,
    lanes_per_world: int,
    validate_output: bool,
    single_precision: bool,
) -> bool:
    """Apply a Runge–Kutta stage or endpoint formula to one state field.

    Args:
        initial_field: Field at the start of the step.
        output_field: Destination for the trial or final values.
        local_world: Row within this model layout.
        weighted_rates: Stage rates and scaled coefficients grouped by layout and field.
        rate_offset: Index of this field's first nonzero term.
        num_rates: Number of nonzero terms for this field.
        use_classical_rk4: Preserve the classical RK4 summation order.
        dt: Full step duration in seconds.
        lane: Thread index within the world.
        lanes_per_world: Number of threads sharing the field.
        validate_output: Check representability before accepting the endpoint.
        single_precision: Require representability in float32.

    Returns:
        Whether all entries assigned to this lane passed validation.
    """
    valid = bool(True)  # noqa: UP018 - mutable Warp loop variable
    for column in range(lane, initial_field.shape[1], lanes_per_world):
        value = initial_field[local_world, column]
        if use_classical_rk4:
            rate = (
                weighted_rates[rate_offset].values[local_world, column]
                + wp.float64(2.0)
                * (
                    weighted_rates[rate_offset + 1].values[local_world, column]
                    + weighted_rates[rate_offset + 2].values[local_world, column]
                )
                + weighted_rates[rate_offset + 3].values[local_world, column]
            ) / wp.float64(6.0)
            value += dt * rate
        else:
            for rate_index in range(rate_offset, rate_offset + num_rates):
                value += (
                    weighted_rates[rate_index].scale
                    * weighted_rates[rate_index].values[local_world, column]
                )
        output_field[local_world, column] = value
        if validate_output:
            valid = valid and is_finite_state_value(value, single_precision)
    return valid


@wp.kernel(enable_backward=False)
def combine_stage_rates_cuda_kernel(
    state_layouts: wp.array[StateUpdate],
    work_ends: wp.array[int],
    weighted_rates: wp.array[_WeightedRate],
    num_rates_per_field: int,
    use_classical_rk4: bool,
    dt: wp.float64,
    stage_time_offset: wp.float64,
    is_endpoint: bool,
    single_precision: bool,
    status_codes: wp.array[int],
    failed_operations: wp.array[int],
    step_operation_id: int,
) -> None:
    """Build a trial state or validate and accept the final Runge–Kutta update.

    Args:
        state_layouts: Initial and output state views for each model layout.
        work_ends: Inclusive final thread index per layout, including padding.
        weighted_rates: Nonzero stage terms in layout, field and tableau order.
        num_rates_per_field: Number of nonzero terms per state field.
        use_classical_rk4: Preserve the classical RK4 summation order.
        dt: Full step duration in seconds.
        stage_time_offset: Time from step entry to this trial or endpoint in seconds.
        is_endpoint: Validate and accept the final state or restore it on failure.
        single_precision: Require representability in float32.
        status_codes: First error code per world in caller order.
        failed_operations: First failing operation per world in caller order.
        step_operation_id: Operation identifier for an invalid endpoint.

    Returns:
        None. Write the trial or accepted state to the output views.
    """
    layout_index, local_thread = locate_work(work_ends, wp.tid())
    fields = state_layouts[layout_index]
    local_world = local_thread // fields.lanes_per_world
    lane = local_thread % fields.lanes_per_world
    if local_world >= fields.time.shape[0]:
        return
    rate_offset = 3 * layout_index * num_rates_per_field
    q_valid = _apply_stage_rates_to_field(
        fields.q,
        fields.next_q,
        local_world,
        weighted_rates,
        rate_offset,
        num_rates_per_field,
        use_classical_rk4,
        dt,
        lane,
        fields.lanes_per_world,
        is_endpoint and not fields.has_free_root,
        single_precision,
    )
    v_valid = _apply_stage_rates_to_field(
        fields.v,
        fields.next_v,
        local_world,
        weighted_rates,
        rate_offset + num_rates_per_field,
        num_rates_per_field,
        use_classical_rk4,
        dt,
        lane,
        fields.lanes_per_world,
        is_endpoint,
        single_precision,
    )
    actuator_state_valid = _apply_stage_rates_to_field(
        fields.actuator_state,
        fields.next_actuator_state,
        local_world,
        weighted_rates,
        rate_offset + 2 * num_rates_per_field,
        num_rates_per_field,
        use_classical_rk4,
        dt,
        lane,
        fields.lanes_per_world,
        is_endpoint,
        single_precision,
    )
    if lane == 0:
        fields.next_time[local_world, 0] = (
            fields.time[local_world, 0] + stage_time_offset
        )
    if fields.has_free_root:
        apply_configuration_row(
            local_world,
            fields.next_q,
            fields.next_q,
            _NORMALIZE,
            True,
            dt,
            fields.next_q,
        )
        if is_endpoint:
            q_valid = _state_field_is_finite(
                fields.next_q, local_world, single_precision
            )
    if is_endpoint:
        valid = all_fields_valid(
            fields.lanes_per_world,
            lane,
            int(q_valid and v_valid and actuator_state_valid),
        )
        if lane == 0:
            finish_state_update(
                fields,
                local_world,
                valid != 0,
                single_precision,
                status_codes,
                failed_operations,
                step_operation_id,
            )


def combine_stage_rates_cuda(
    state: State,
    dt: float,
    stages: list[StateDerivative],
    weights: tuple[float, ...],
    elapsed: float,
    out: State,
    *,
    world_ids: dict | None = None,
    status: WarpStatus | None = None,
) -> State:
    """Combine retained stage rates for a Runge–Kutta trial or endpoint on CUDA.

    Args:
        state: Initial state.
        dt: Step duration.
        stages: Derivatives retained up to this point.
        weights: Tableau coefficients.
        elapsed: Trial clock offset.
        out: Private destination.
        world_ids: Local to global indices for an endpoint.
        status: Sticky diagnostics for an endpoint.

    Returns:
        Trial or validated endpoint in working precision.
    """
    run = state.runtime
    state_layouts = []
    weighted_rates = []
    # A zero row copies the entry state. Bind a dummy slot for its empty table.
    terms = [
        (stage, dt * weight)
        for stage, weight in zip(stages, weights, strict=True)
        if weight
    ]
    for model in run.groups:
        fields = bind_state_update(state, out, model, world_ids)
        state_layouts.append(fields)
        for field in range(3):
            for stage, scale in terms:
                rate = _WeightedRate()
                if field != 2 or fields.actuator_state.size:
                    rate.values = rate_field(stage[field], model)
                rate.scale = scale
                weighted_rates.append(rate)
    launch_layout_batch(
        combine_stage_rates_cuda_kernel,
        bind_layout_descriptors(StateUpdate, state_layouts, run.device),
        [state_update_thread_count(fields) for fields in state_layouts],
        run.device,
        bind_layout_descriptors(
            _WeightedRate, weighted_rates or [_WeightedRate()], run.device
        ),
        len(terms),
        weights == RK4_WEIGHTS,
        wp.float64(dt),
        wp.float64(elapsed),
        status is not None,
        run.dtype == "float32",
        status.code if status is not None else None,
        status.operation if status is not None else None,
        OPERATION_IDS["fixed_step"],
    )
    return out


def advance_runge_kutta_cuda(
    state: State,
    dt: float,
    *,
    rates: Callable[[State, int], StateDerivative],
    status: WarpStatus,
    out: State,
    operator: ExplicitRungeKutta,
    trials: tuple[State, ...],
    world_ids: dict,
) -> tuple[State, WarpStatus]:
    """Advance one explicit Runge–Kutta step and validate its endpoint on CUDA.

    Args:
        state: Accepted input.
        dt: Step duration.
        rates: Coupled evaluation with diagnostics.
        status: Accumulated errors.
        out: Independent endpoint.
        operator: Explicit tableau.
        trials: Private intermediate states.
        world_ids: Global rows by layout.

    Returns:
        Accepted state and accumulated errors.
    """
    stages = operator._evaluate_stages(
        state, dt, rates, state.runtime._ops.integration, trials.__getitem__
    )
    return combine_stage_rates_cuda(
        state, dt, stages, operator.weights, dt, out, world_ids=world_ids, status=status
    ), status
