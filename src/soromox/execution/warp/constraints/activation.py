# ruff: noqa: UP018
"""Locate and resolve unilateral constraint activations during a step."""

from collections.abc import Callable
from contextvars import ContextVar
from typing import Any

import warp as wp

from ...arrays import Parameters, State
from ...constraints import (
    InitialConstraintResponse,
    is_unilateral,
    replace_configuration_and_velocity,
    width,
)
from ...status import OPERATION_IDS
from .. import groups
from ..scheduling import commands as submit
from ..status import WarpStatus
from .equations import (
    _constraint_kinematics,
    _local_groups,
    evaluate_constraint_rates_kernel,
)
from .solver import _response, _solve_world

# Eager derivative recordings need the observed number of events. Normal
# integration and captured steps keep the counts entirely on the device.
observe_activation_counts: ContextVar[Callable[[wp.array], None] | None] = ContextVar(
    "observe_activation_counts", default=None
)


@wp.kernel(enable_backward=False)
def project_coordinate_limits_kernel(
    q: wp.array2d[Any],
    v: wp.array2d[Any],
    time: wp.array2d[Any],
    q0: wp.array2d[Any],
    v0: wp.array2d[Any],
    time0: wp.array2d[Any],
    lower_coordinate_limit: wp.float64,
    upper_coordinate_limit: wp.float64,
    out_q: wp.array2d[Any],
    out_v: wp.array2d[Any],
    codes: wp.array[int],
) -> None:
    """Locate when a scalar coordinate reaches a bound by interpolating velocity.

    Args:
        q: Proposed configuration.
        v: Proposed velocity.
        time: Trial time.
        q0: Accepted configuration.
        v0: Accepted velocity.
        time0: Start time, equal to trial time for a stage.
        lower_coordinate_limit: Minimum admissible coordinate.
        upper_coordinate_limit: Maximum admissible coordinate.
        out_q: Projected configuration.
        out_v: Projected velocity.
        codes: Per world diagnostics.

    Returns:
        None. Store the endpoint after enforcing the coordinate bounds.
    """
    w = wp.tid()
    position = wp.float64(q[w, 0])
    velocity = wp.float64(v[w, 0])
    start = wp.float64(q0[w, 0])
    rate = wp.float64(v0[w, 0])
    dt = wp.float64(time[w, 0] - time0[w, 0])
    if (
        dt > wp.float64(0.0)
        and rate != wp.float64(0.0)
        and lower_coordinate_limit < upper_coordinate_limit
    ):
        sign = wp.where(rate > wp.float64(0.0), wp.float64(1.0), wp.float64(-1.0))
        gap = wp.where(
            rate > wp.float64(0.0),
            upper_coordinate_limit - start,
            start - lower_coordinate_limit,
        )
        acceleration = sign * (rate - velocity) / dt
        if wp.isfinite(gap):
            discriminant = rate * rate - wp.float64(2.0) * acceleration * gap
            if discriminant > wp.float64(0.0):
                activation_time = (
                    wp.float64(2.0) * gap / (wp.abs(rate) + wp.sqrt(discriminant))
                )
                if activation_time <= dt:
                    velocity = (
                        -sign
                        * wp.max(acceleration, wp.float64(0.0))
                        * (dt - activation_time)
                    )
                    position = (
                        start
                        + sign * gap
                        + wp.float64(0.5) * velocity * (dt - activation_time)
                    )
    if (position <= lower_coordinate_limit and velocity < wp.float64(0.0)) or (
        position >= upper_coordinate_limit and velocity > wp.float64(0.0)
    ):
        velocity = wp.float64(0.0)
    out_q[w, 0] = type(q[w, 0])(
        wp.clamp(position, lower_coordinate_limit, upper_coordinate_limit)
    )
    out_v[w, 0] = type(v[w, 0])(velocity)
    codes[w] = wp.where(
        lower_coordinate_limit <= upper_coordinate_limit
        and wp.isfinite(q[w, 0])
        and wp.isfinite(v[w, 0]),
        0,
        3,
    )


@wp.func
def _activation_time(
    gap: wp.float64, rate: wp.float64, acceleration: wp.float64, tolerance: wp.float64
) -> wp.float64:
    """Find the positive closing root of a quadratic gap.

    Args:
        gap: Current signed distance.
        rate: Relative normal velocity.
        acceleration: Interpolated relative acceleration.
        tolerance: Gap tolerance.

    Returns:
        Time until the bound becomes active or a negative value for no crossing.
    """
    zero = wp.float64(0.0)
    if gap > tolerance or (rate > tolerance and acceleration < zero):
        distance = wp.max(gap, zero)
        disc = rate * rate - wp.float64(2.0) * acceleration * distance
        if disc > zero:
            root = wp.sqrt(disc)
            if rate > zero and acceleration < zero:
                return -(rate + root) / acceleration
            if root > rate:
                return wp.float64(2.0) * distance / (root - rate)
    return wp.float64(-1.0)


@wp.kernel(enable_backward=False)
def check_activation_response_kernel(
    time0: wp.array2d[Any],
    time1: wp.array2d[Any],
    gap: wp.array2d[wp.float64],
    speed: wp.array2d[wp.float64],
    end_speed: wp.array2d[wp.float64],
    bilateral: int,
    tolerance: wp.float64,
    required: wp.array[int],
) -> None:
    """Check the first crossing before factoring the physical inertia.

    Args:
        time0: Initial times.
        time1: Trial times.
        gap: Initial signed distances.
        speed: Initial relative velocities.
        end_speed: Endpoint relative velocities.
        bilateral: Number of permanent rows.
        tolerance: Gap tolerance used by the event solver.
        required: Shared integer cleared before launch.

    Returns:
        None. Any crossing requests all columns for subsequent coupled events.
    """
    w = wp.tid()
    dt = wp.float64(time1[w, 0] - time0[w, 0])
    if dt > wp.float64(0.0):
        for i in range(bilateral, gap.shape[1]):
            acceleration = (end_speed[w, i] - speed[w, i]) / dt
            activation_time = _activation_time(
                gap[w, i], speed[w, i], acceleration, tolerance
            )
            if activation_time > wp.float64(0.0) and activation_time <= dt:
                wp.atomic_max(required, 0, 1)
                break


@wp.kernel(enable_backward=False)
def resolve_constraint_activations_kernel(
    time0: wp.array2d[Any],
    time1: wp.array2d[Any],
    initial_v: wp.array2d[Any],
    trial_v: wp.array2d[Any],
    gap: wp.array2d[wp.float64],
    speed: wp.array2d[wp.float64],
    end_speed: wp.array2d[wp.float64],
    free_acceleration: wp.array2d[wp.float64],
    sustained_acceleration: wp.array2d[wp.float64],
    jacobian: wp.array3d[wp.float64],
    response: wp.array3d[wp.float64],
    bilateral: int,
    tolerance: wp.float64,
    system: wp.array3d[wp.float64],
    active: wp.array2d[int],
    mask: wp.array2d[wp.float64],
    incident: wp.array2d[wp.float64],
    reaction: wp.array2d[wp.float64],
    force: wp.array2d[wp.float64],
    rank: wp.array[int],
    dependent: wp.array[int],
    codes: wp.array[int],
    zero_load: wp.array2d[Any],
    jump: wp.array2d[Any],
    velocity: wp.array2d[Any],
    displacement: wp.array2d[Any],
    activation_counts: wp.array[int],
) -> None:
    """March each world from one simultaneous impulse to the next.

    Args:
        time0: Accepted start time.
        time1: Proposed end time.
        initial_v: Initial generalized velocity.
        trial_v: Proposed generalized velocity.
        gap: Signed distances updated at each event.
        speed: Relative normal speeds updated after each impulse.
        end_speed: Endpoint speeds converted to relative accelerations.
        free_acceleration: Interpolated row accelerations before new events.
        sustained_acceleration: Previous reaction contribution in generalized coordinates.
        jacobian: Initial constraint directions.
        response: Inverse inertia applied to each row.
        bilateral: Number of permanent rows.
        tolerance: Gap tolerance for coincident events.
        system: Elimination scratch shared by all events.
        active: Active row flags.
        mask: Eligibility gaps for the impulse solve.
        incident: Closing velocities.
        reaction: Impulse multipliers.
        force: Generalized impulse scratch.
        rank: Independent row count.
        dependent: Dependent row count.
        codes: Per-world diagnostics for failed solves or stalled time advancement.
        zero_load: Zero free velocity for the jump solve.
        jump: Change in generalized velocity.
        velocity: Corrected endpoint velocity.
        displacement: Integrated tangent motion from the start.
        activation_counts: Number of distinct constraint activation times per world.

    Returns:
        None. Write the corrected motion and event diagnostics.
    """
    w = wp.tid()
    zero = wp.float64(0.0)
    half = wp.float64(0.5)
    dt = wp.float64(time1[w, 0] - time0[w, 0])
    rows = gap.shape[1]
    dofs = jacobian.shape[2]
    activation_counts[w] = 0
    codes[w] = 0
    for k in range(dofs):
        sustained_acceleration[w, k] = zero
        velocity[w, k] = trial_v[w, k]
        displacement[w, k] = type(trial_v[w, k])(zero)
    if dt <= zero:
        return
    for i in range(bilateral, rows):
        end_speed[w, i] = (end_speed[w, i] - speed[w, i]) / dt
        free_acceleration[w, i] = end_speed[w, i]
    remaining = dt
    while remaining > zero:
        first = remaining
        found = bool(False)
        for i in range(bilateral, rows):
            activation_time = _activation_time(
                gap[w, i], speed[w, i], end_speed[w, i], tolerance
            )
            if activation_time > zero and activation_time <= first:
                first = activation_time
                found = True
        if not found:
            break
        if remaining - first >= remaining:
            codes[w] = 3
            return
        remaining -= first
        for i in range(rows):
            mask[w, i] = wp.float64(1.0)
            incident[w, i] = zero
            if i >= bilateral:
                before = speed[w, i]
                speed[w, i] += first * end_speed[w, i]
                gap[w, i] += half * first * (before + speed[w, i])
                if gap[w, i] <= tolerance:
                    mask[w, i] = zero
                    incident[w, i] = speed[w, i]
        _solve_world(
            w,
            jacobian,
            response,
            zero_load,
            incident,
            mask,
            mask,
            bilateral,
            active,
            3,
            zero,
            tolerance,
            tolerance,
            system,
            reaction,
            force,
            rank,
            dependent,
            codes,
            jump,
        )
        if codes[w] != 0:
            return
        for k in range(dofs):
            change = wp.float64(jump[w, k])
            motion = wp.float64(displacement[w, k])
            if activation_counts[w] == 0:
                motion = (
                    half
                    * dt
                    * (wp.float64(initial_v[w, k]) + wp.float64(trial_v[w, k]))
                )
            displacement[w, k] = type(trial_v[w, k])(motion + remaining * change)
            velocity[w, k] += jump[w, k]
        activation_counts[w] += 1
        for i in range(bilateral, rows):
            for k in range(dofs):
                speed[w, i] += jacobian[w, i, k] * wp.float64(jump[w, k])
        if remaining <= zero:
            break
        # Keep only binding stops after the impulse. Reuse the response and
        # scratch for the acceleration solve, including bilateral reactions.
        for i in range(bilateral, rows):
            incident[w, i] = zero
            if gap[w, i] <= tolerance and speed[w, i] <= tolerance:
                incident[w, i] = free_acceleration[w, i]
                mask[w, i] = zero
            else:
                mask[w, i] = wp.float64(1.0)
        _solve_world(
            w,
            jacobian,
            response,
            zero_load,
            incident,
            mask,
            mask,
            bilateral,
            active,
            3,
            zero,
            tolerance,
            tolerance,
            system,
            reaction,
            force,
            rank,
            dependent,
            codes,
            jump,
        )
        if codes[w] != 0:
            return
        for k in range(dofs):
            increment = (
                wp.float64(jump[w, k]) - sustained_acceleration[w, k]
            ) * remaining
            sustained_acceleration[w, k] = wp.float64(jump[w, k])
            velocity[w, k] += type(trial_v[w, k])(increment)
            displacement[w, k] += type(trial_v[w, k])(half * increment * remaining)
        for i in range(bilateral, rows):
            end_speed[w, i] = free_acceleration[w, i]
            for k in range(dofs):
                end_speed[w, i] += jacobian[w, i, k] * sustained_acceleration[w, k]


@wp.kernel
def select_activation_configuration_kernel(
    initial_q: wp.array2d[Any],
    trial_q: wp.array2d[Any],
    activation_counts: wp.array[int],
    base: wp.array2d[Any],
) -> None:
    """Select the configuration for tangent retraction.

    Args:
        initial_q: Accepted configuration.
        trial_q: Proposed configuration for worlds with no new activations.
        activation_counts: Number of distinct constraint activation times per world.
        base: Retraction origins.

    Returns:
        None. Write the starting pose for each world.
    """
    w, j = wp.tid()
    base[w, j] = wp.where(activation_counts[w] != 0, initial_q[w, j], trial_q[w, j])


def project_coordinate_limits(
    trial_state: State,
    initial_state: State | None,
    lower_coordinate_limit: float,
    upper_coordinate_limit: float,
) -> tuple[State, WarpStatus]:
    """Enforce the lower and upper bounds of a single coordinate.

    Args:
        trial_state: Trial state.
        initial_state: Accepted start for an endpoint, otherwise None.
        lower_coordinate_limit: Lower bound.
        upper_coordinate_limit: Upper bound.

    Returns:
        Corrected configuration and velocity with per world diagnostics.
    """
    start = trial_state if initial_state is None else initial_state
    q = wp.empty_like(trial_state.q)
    v = wp.empty_like(trial_state.v)
    status = trial_state.runtime.status()
    submit.zero(status.code)
    codes = wp.empty_like(status.code)
    submit.launch(
        project_coordinate_limits_kernel,
        q.shape[0],
        inputs=[
            trial_state.q,
            trial_state.v,
            trial_state.time,
            start.q,
            start.v,
            start.time,
            wp.float64(lower_coordinate_limit),
            wp.float64(upper_coordinate_limit),
        ],
        outputs=[q, v, codes],
        device=q.device,
    )
    status.record(codes, OPERATION_IDS["constraint_dynamics"])
    return replace_configuration_and_velocity(trial_state, q, v), status


def resolve_constraint_activations(
    params: Parameters,
    initial_state: State,
    trial_state: State,
    initial_response: InitialConstraintResponse | None = None,
) -> tuple[State, WarpStatus]:
    """Apply impulses when unilateral constraints become active during a step.

    Resolve constraints that activate together in one solve. Reuse the
    initial inertia response for subsequent activations.

    Args:
        params: Mechanical inputs.
        initial_state: Accepted state at the interval start.
        trial_state: Proposed endpoint before projection.
        initial_response: Physical response and equations evaluated at the start.

    Returns:
        Retracted endpoint and sticky per-world diagnostics.
    """
    runtime = initial_state.runtime
    if len(runtime.groups) > 1:
        status = runtime.status()
        fields = {}
        for group in _local_groups(initial_state):
            corrected, check = resolve_constraint_activations(
                group.pack(params), group.pack(initial_state), group.pack(trial_state)
            )
            groups.transfer_status(check, status, gather=False)
            fields.update(corrected._leaves)
        return type(initial_state)(runtime, fields), status
    owners = runtime.constraint_owners[runtime.models[0]]
    if not owners or not is_unilateral(owners[-1]):
        return trial_state, runtime.status()
    status = runtime.status()
    submit.zero(status.code)
    if initial_response is not None and initial_response.equations is not None:
        gap, speed, jacobian, _ = initial_response.equations
        response = initial_response.response
    else:
        gap, jacobian, _ = _constraint_kinematics(params, initial_state, owners)
        speed = wp.empty_like(gap)
        submit.launch(
            evaluate_constraint_rates_kernel,
            gap.shape,
            inputs=[jacobian, initial_state.v, speed],
            device=runtime.device,
        )
        response = None
    _, last, _ = _constraint_kinematics(params, trial_state, owners)
    end_speed = wp.empty_like(gap)
    submit.launch(
        evaluate_constraint_rates_kernel,
        gap.shape,
        inputs=[last, trial_state.v, end_speed],
        device=runtime.device,
    )
    worlds, rows = gap.shape
    bilateral = sum(width(row) for row in owners if not is_unilateral(row))
    tolerance = wp.float64(1e-11 if runtime.dtype == "float64" else 3e-5)
    if response is None:
        required = wp.empty(1, dtype=int, device=runtime.device)
        submit.zero(required)
        submit.launch(
            check_activation_response_kernel,
            worlds,
            inputs=[
                initial_state.time,
                trial_state.time,
                gap,
                speed,
                end_speed,
                bilateral,
                tolerance,
                required,
            ],
            device=runtime.device,
        )
        with submit.prepare(submit.current_tables()) as commands:
            response = _response(params, initial_state, jacobian, status=status)
        submit.execute_if(required, commands)
    codes = wp.empty(worlds, dtype=int, device=runtime.device)
    activation_counts = wp.empty_like(codes)
    delta = wp.empty_like(trial_state.v)
    velocity = wp.empty_like(delta)
    zero = wp.empty_like(delta)
    submit.zero(zero)
    submit.launch(
        resolve_constraint_activations_kernel,
        worlds,
        inputs=[
            initial_state.time,
            trial_state.time,
            initial_state.v,
            trial_state.v,
            gap,
            speed,
            end_speed,
            wp.empty_like(gap),
            wp.empty(delta.shape, dtype=wp.float64, device=runtime.device),
            jacobian,
            response,
            bilateral,
            tolerance,
            wp.empty((worlds, rows, rows), dtype=wp.float64, device=runtime.device),
            wp.empty(gap.shape, dtype=int, device=runtime.device),
            wp.empty_like(gap),
            wp.empty_like(gap),
            wp.empty_like(gap),
            wp.empty(delta.shape, dtype=wp.float64, device=runtime.device),
            wp.empty_like(codes),
            wp.empty_like(codes),
            codes,
            zero,
            wp.empty_like(delta),
            velocity,
            delta,
            activation_counts,
        ],
        device=runtime.device,
    )
    if (observe := observe_activation_counts.get()) is not None:
        observe(activation_counts)
    status.record(codes, OPERATION_IDS["constraint_dynamics"])
    base = wp.empty_like(trial_state.q)
    submit.launch(
        select_activation_configuration_kernel,
        base.shape,
        inputs=[initial_state.q, trial_state.q, activation_counts, base],
        device=runtime.device,
    )
    q = runtime._ops.apply_configuration_operation(
        base,
        delta,
        "retract",
        has_free_root=runtime.models[0].spec.root_joint.kind == "free",
    )
    return replace_configuration_and_velocity(trial_state, q, velocity), status
