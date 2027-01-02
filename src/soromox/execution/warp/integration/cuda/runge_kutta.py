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
    bind_update,
    finish_update,
    rate_field,
    update_threads,
)


@wp.struct
class _WeightedRate:
    """One field of a stage rate and its scaled tableau coefficient."""

    values: wp.array2d[wp.float64]
    scale: wp.float64


@wp.func
def _combine_field(
    initial: wp.array2d[wp.float64],
    target: wp.array2d[wp.float64],
    row: int,
    rates: wp.array[_WeightedRate],
    start: int,
    count: int,
    classical: bool,
    dt: wp.float64,
    lane: int,
    lanes: int,
    validate: bool,
    single_precision: bool,
) -> bool:
    """Apply one tableau row in the same order as the individual field kernels.

    Args:
        initial: Field at step entry.
        target: Independent output field.
        row: Local world.
        rates: Retained rates grouped by layout and field.
        start: First contributing derivative.
        count: Number of nonzero coefficients.
        classical: Use the classical RK4 summation order.
        dt: Full step duration.
        lane: Local coordinate thread.
        lanes: Number of threads per world.
        validate: Check final values for overflow.
        single_precision: Require representability in float32.

    Returns:
        Whether every assigned entry passed validation.
    """
    valid = bool(True)  # noqa: UP018 - mutable Warp loop variable
    for col in range(lane, initial.shape[1], lanes):
        value = initial[row, col]
        if classical:
            rate = (
                rates[start].values[row, col]
                + wp.float64(2.0)
                * (
                    rates[start + 1].values[row, col]
                    + rates[start + 2].values[row, col]
                )
                + rates[start + 3].values[row, col]
            ) / wp.float64(6.0)
            value += dt * rate
        else:
            for i in range(start, start + count):
                value += rates[i].scale * rates[i].values[row, col]
        target[row, col] = value
        if validate:
            valid = valid and is_finite_state_value(value, single_precision)
    return valid


@wp.kernel(enable_backward=False)
def combine_stages_cuda_kernel(
    layouts: wp.array[StateUpdate],
    ends: wp.array[int],
    rates: wp.array[_WeightedRate],
    count: int,
    classical: bool,
    dt: wp.float64,
    elapsed: wp.float64,
    commit: bool,
    single_precision: bool,
    codes: wp.array[int],
    operations: wp.array[int],
    step_id: int,
) -> None:
    """Build an intermediate proposal or accept the final weighted update.

    Args:
        layouts: Input and output views.
        ends: Inclusive world bounds.
        rates: Nonzero terms in tableau order for each field.
        count: Terms per field.
        classical: Preserve the RK4 grouping.
        dt: Integration interval.
        elapsed: Offset from the accepted clock.
        commit: Validate the endpoint after the last rate.
        single_precision: Check representability in the public state.
        codes: Earlier failures in global order.
        operations: First failure owner per world.
        step_id: Identifier for an invalid endpoint.

    Returns:
        None. Publish a trial or one complete accepted state.
    """
    index, local = locate_work(ends, wp.tid())
    fields = layouts[index]
    row = local // fields.lanes
    lane = local % fields.lanes
    if row >= fields.time.shape[0]:
        return
    first = 3 * index * count
    q_valid = _combine_field(
        fields.q,
        fields.next_q,
        row,
        rates,
        first,
        count,
        classical,
        dt,
        lane,
        fields.lanes,
        commit and not fields.free,
        single_precision,
    )
    v_valid = _combine_field(
        fields.v,
        fields.next_v,
        row,
        rates,
        first + count,
        count,
        classical,
        dt,
        lane,
        fields.lanes,
        commit,
        single_precision,
    )
    memory_valid = _combine_field(
        fields.actuator_state,
        fields.next_actuator_state,
        row,
        rates,
        first + 2 * count,
        count,
        classical,
        dt,
        lane,
        fields.lanes,
        commit,
        single_precision,
    )
    if lane == 0:
        fields.next_time[row, 0] = fields.time[row, 0] + elapsed
    if fields.free:
        apply_configuration_row(
            row, fields.next_q, fields.next_q, _NORMALIZE, True, dt, fields.next_q
        )
        if commit:
            q_valid = _state_field_is_finite(fields.next_q, row, single_precision)
    if commit:
        valid = all_fields_valid(
            fields.lanes, lane, int(q_valid and v_valid and memory_valid)
        )
        if lane == 0:
            finish_update(
                fields, row, valid != 0, single_precision, codes, operations, step_id
            )


def combine_cuda(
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
    """Bind one explicit update to stable stage storage.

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
    layouts = []
    rates = []
    # A zero row copies the entry state. Bind a dummy slot for its empty table.
    terms = [
        (stage, dt * weight)
        for stage, weight in zip(stages, weights, strict=True)
        if weight
    ]
    for model in run.groups:
        fields = bind_update(state, out, model, world_ids)
        layouts.append(fields)
        for field in range(3):
            for stage, scale in terms:
                rate = _WeightedRate()
                if field != 2 or fields.actuator_state.size:
                    rate.values = rate_field(stage[field], model)
                rate.scale = scale
                rates.append(rate)
    launch_layout_batch(
        combine_stages_cuda_kernel,
        bind_layout_descriptors(StateUpdate, layouts, run.device),
        [update_threads(fields) for fields in layouts],
        run.device,
        bind_layout_descriptors(_WeightedRate, rates or [_WeightedRate()], run.device),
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


def advance_explicit_cuda(
    state: State,
    dt: float,
    *,
    rates: Callable,
    status: WarpStatus,
    out: State,
    operator: ExplicitRungeKutta,
    trials: tuple[State, ...],
    world_ids: dict,
) -> tuple[State, WarpStatus]:
    """Run the shared explicit stages and fuse endpoint validation.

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
    return combine_cuda(
        state, dt, stages, operator.weights, dt, out, world_ids=world_ids, status=status
    ), status
