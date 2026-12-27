# ruff: noqa: UP018
"""Warp stage combinations, rollback and sparse endpoint recording."""

from dataclasses import dataclass, field
from typing import Any

import warp as wp

from ...arrays import State
from ...integration import RK4, Continuation, Rollout
from ..status import WarpStatus


@wp.kernel
def _advance_kernel(
    x: wp.array2d[Any],
    dt: wp.float64,
    a: wp.array2d[Any],
    b: wp.array2d[Any],
    c: wp.array2d[Any],
    d: wp.array2d[Any],
    rk: bool,
    clock: bool,
    y: wp.array2d[Any],
):
    """Combine one continuous field.

    Args:
        x: Original state field.
        dt: Stage size in seconds.
        a: First derivative.
        b: Second derivative.
        c: Third derivative.
        d: Fourth derivative.
        rk: Apply the classical RK4 weights.
        clock: Use a unit time derivative.
        y: Trial result.
    """
    w, j = wp.tid()
    rate = wp.float64(a[w, j])
    if clock:
        rate = wp.float64(1.0)
    elif rk:
        rate = (
            rate
            + wp.float64(2.0) * (wp.float64(b[w, j]) + wp.float64(c[w, j]))
            + wp.float64(d[w, j])
        ) / wp.float64(6.0)
    y[w, j] = x[w, j] + type(x[w, j])(dt * rate)


@dataclass
class _Stage:
    """Keep each derivative live until the final weighted sum."""

    status: WarpStatus
    codes: wp.array
    acceleration: wp.array | dict
    projection: dict = field(default_factory=dict)


@dataclass
class _StepStorage:
    """Scratch local to a single rollout, shared across accepted steps."""

    stages: tuple[_Stage, ...]
    trials: tuple[State, ...]
    world_ids: dict


@wp.func
def _finite_row(values: wp.array2d[Any], row: int) -> bool:
    """Check one continuous field before accepting the proposal.

    Args:
        values: Proposed state field.
        row: Model-local world index.

    Returns:
        Whether all entries are finite.
    """
    for column in range(values.shape[1]):  # noqa: SIM110 - Warp requires an explicit device loop.
        if not wp.isfinite(values[row, column]):
            return False
    return True


@wp.func
def _copy_row(values: wp.array2d[Any], out: wp.array2d[Any], row: int) -> None:
    """Copy one complete field for an accepted or rolled back world.

    Args:
        values: Selected field.
        out: Independent destination.
        row: Model-local world index.
    """
    for column in range(values.shape[1]):
        out[row, column] = values[row, column]


@wp.kernel
def _commit_kernel(
    world_ids: wp.array[int],
    status_codes: wp.array[int],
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
    codes: wp.array[int],
) -> None:
    """Check the complete proposal and commit one world atomically.

    Args:
        world_ids: Local to global row map.
        status_codes: Earlier failures in global order.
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
        codes: Validation results in global order.
    """
    row = wp.tid()
    world = world_ids[row]
    valid = (
        _finite_row(trial_q, row)
        and _finite_row(trial_v, row)
        and _finite_row(trial_actuator_state, row)
        and _finite_row(trial_time, row)
    )
    codes[world] = wp.where(valid, 0, 1)
    if valid and status_codes[world] == 0:
        _copy_row(trial_q, out_q, row)
        _copy_row(trial_v, out_v, row)
        _copy_row(trial_actuator_state, out_actuator_state, row)
        _copy_row(trial_time, out_time, row)
    else:
        _copy_row(q, out_q, row)
        _copy_row(v, out_v, row)
        _copy_row(actuator_state, out_actuator_state, row)
        _copy_row(time, out_time, row)


@wp.kernel
def _save_kernel(x: wp.array2d[Any], slot: int, history: wp.array3d[Any]):
    """Save one field at an accepted endpoint.

    Args:
        x: Current state.
        slot: Save index.
        history: Output storage.
    """
    w, j = wp.tid()
    history[w, slot, j] = x[w, j]


@wp.kernel
def _valid_kernel(codes: wp.array[int], valid: wp.array[bool]):
    """Mark successful endpoints.

    Args:
        codes: Status of each world.
        valid: Continuation mask.
    """
    w = wp.tid()
    valid[w] = codes[w] == 0


@wp.kernel
def _resume_kernel(valid: wp.array[bool], codes: wp.array[int]):
    """Validate restart eligibility.

    Args:
        valid: Checkpoint mask.
        codes: World status.
    """
    w = wp.tid()
    if not valid[w]:
        codes[w] = 1


def advance(state, dt, stages, semi_implicit=False, *, out=None):
    """Compute the stage with model specific widths.

    Args:
        state: Last accepted state.
        dt: Stage duration.
        stages: One or four derivatives.
        semi_implicit: Use the updated velocity for position.
        out: Private trial state for this stage.

    Returns:
        Trial state in caller precision.
    """
    fields = {} if out is None else out._leaves
    for model in state.runtime.groups:
        for name, i in (("v", 1), ("q", 0), ("actuator_state", 2), ("time", 3)):
            key = model, None, name
            x = state._leaves[key]
            if out is None:
                fields[key] = wp.empty_like(x)
            y = fields[key]
            if not x.size:
                continue
            values = []
            for stage in stages:
                rate = x if name == "time" else stage[i]
                if isinstance(rate, dict):
                    rate = rate[model]
                if semi_implicit and name == "q":
                    rate = fields[model, None, "v"]
                values.append(rate)
            if len(values) == 1:
                values *= 4
            wp.launch(
                _advance_kernel,
                x.shape,
                inputs=[
                    x,
                    wp.float64(dt),
                    *values,
                    len(stages) == 4,
                    name == "time",
                    y,
                ],
                device=x.device,
            )
    return State(state.runtime, fields) if out is None else out


def commit(state, proposal, status, out, *, scratch=None):
    """Validate all fields before committing any world.

    Args:
        state: Original state.
        proposal: Trial state.
        status: Accumulated device diagnostics.
        out: Optional independent destination.
        scratch: World indices and temporary diagnostics for the rollout.

    Returns:
        Accepted state and sticky status.
    """
    run = state.runtime
    if out is None:
        out = State(run, {k: wp.empty_like(x) for k, x in state._leaves.items()})
    if not isinstance(out, State) or out.runtime is not run:
        raise ValueError("Expected out from this runtime")
    used = {x.ptr for x in state._leaves.values() if x.size}
    for k, x in state._leaves.items():
        dest = out._leaves[k]
        run._ops.validate(run, dest, "out")
        if dest.shape != x.shape or (x.size and dest.ptr in used):
            raise ValueError("Expected independent state output")
        used.add(dest.ptr)
    codes = wp.empty_like(status.code) if scratch is None else scratch.stages[0].codes
    for model, ids in run.groups.items():
        rows = (
            wp.array(ids, dtype=int, device=run.device)
            if scratch is None
            else scratch.world_ids[model]
        )
        fields = [
            source._leaves[model, None, key]
            for source in (state, proposal, out)
            for key in ("q", "v", "actuator_state", "time")
        ]
        wp.launch(
            _commit_kernel,
            len(ids),
            inputs=[rows, status.code, *fields[:8]],
            outputs=[*fields[8:], codes],
            device=run.device,
        )
    status.record(codes, 11)
    return out, status


def rollout(owner, params, state, control, count, ids, valid):
    """Allocate recording buffers and advance the fixed grid.

    Args:
        owner: Bound integrator.
        params: Physical parameters.
        state: Initial state.
        control: Constant command.
        count: Number of steps.
        ids: Selected endpoints.
        valid: Optional continuation mask.

    Returns:
        History and world diagnostics.
    """
    run = owner.runtime
    status = run.status()
    if valid is not None:
        codes = wp.zeros_like(status.code)
        wp.launch(
            _resume_kernel, run.num_worlds, inputs=[valid, codes], device=run.device
        )
        status.record(codes, 11)
    samples = {
        k: wp.empty((x.shape[0], len(ids), x.shape[1]), dtype=x.dtype, device=x.device)
        for k, x in state._leaves.items()
    }
    slots = {i: j for j, i in enumerate(ids)}

    def empty_state() -> State:
        """Reserve storage overwritten by a full trial or commit.

        Returns:
            Independent storage with the input layout.
        """
        return State(
            run, {key: wp.empty_like(value) for key, value in state._leaves.items()}
        )

    def stage() -> _Stage:
        """Reserve one derivative with shared sticky diagnostics.

        Returns:
            Independent acceleration and projection destinations.
        """
        outputs = {model: wp.empty_like(state[model].v) for model in run.groups}
        return _Stage(
            status,
            codes,
            next(iter(outputs.values())) if len(outputs) == 1 else outputs,
        )

    buffers = (empty_state(), empty_state())
    codes = wp.empty_like(status.code)
    num_stages = 4 if isinstance(owner.method, RK4) else 1
    scratch = _StepStorage(
        tuple(stage() for _ in range(num_stages)),
        tuple(empty_state() for _ in range(num_stages)),
        {
            m: wp.array(rows, dtype=int, device=run.device)
            for m, rows in run.groups.items()
        },
    )
    for i in range(count + 1):
        if i:
            state, status = owner._advance(
                params, state, control, status, buffers[i % 2], scratch=scratch
            )
        if i in slots:
            for k, x in state._leaves.items():
                if x.size:
                    wp.launch(
                        _save_kernel,
                        x.shape,
                        inputs=[x, slots[i], samples[k]],
                        device=run.device,
                    )
    valid = wp.empty(run.num_worlds, dtype=bool, device=run.device)
    wp.launch(
        _valid_kernel, run.num_worlds, inputs=[status.code, valid], device=run.device
    )
    times = {
        m: samples[m, None, "time"].reshape((len(rows), len(ids)))
        for m, rows in run.groups.items()
    }
    return Rollout(
        next(iter(times.values())) if len(times) == 1 else times,
        State(run, samples),
        Continuation(owner, state, valid),
    ), status
