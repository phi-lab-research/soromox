# ruff: noqa: UP018
"""Warp stage combinations, rollback and sparse endpoint recording."""

from typing import Any

import warp as wp

from ...arrays import State
from ...integration import Continuation, Rollout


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


@wp.kernel
def _check_kernel(x: wp.array2d[Any], ids: wp.array[int], codes: wp.array[int]):
    """Validate complete rows.

    Args:
        x: Trial values.
        ids: Global world mapping.
        codes: Accumulated invalid flags.
    """
    w = wp.tid()
    for j in range(x.shape[1]):
        if not wp.isfinite(x[w, j]):
            codes[ids[w]] = 1


@wp.kernel
def _commit_kernel(
    ids: wp.array[int],
    codes: wp.array[int],
    old: wp.array2d[Any],
    trial: wp.array2d[Any],
    out: wp.array2d[Any],
):
    """Retain the accepted state of every failed row.

    Args:
        ids: Global world mapping.
        codes: Sticky failure codes.
        old: Last accepted state.
        trial: Proposed endpoint.
        out: Destination.
    """
    w, j = wp.tid()
    out[w, j] = wp.where(codes[ids[w]] == 0, trial[w, j], old[w, j])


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


def advance(state, dt, stages, semi_implicit=False):
    """Compute the stage with model specific widths.

    Args:
        state: Last accepted state.
        dt: Stage duration.
        stages: One or four derivatives.
        semi_implicit: Use the updated velocity for position.

    Returns:
        Trial state in caller precision.
    """
    fields = {}
    for model in state.runtime.groups:
        for name, i in (("v", 1), ("q", 0), ("actuator_state", 2), ("time", 3)):
            key = model, None, name
            x = state._leaves[key]
            y = fields[key] = wp.empty_like(x)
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
    return State(state.runtime, fields)


def commit(state, proposal, status, out):
    """Validate all fields before committing any world.

    Args:
        state: Original state.
        proposal: Trial state.
        status: Accumulated device diagnostics.
        out: Optional independent destination.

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
    codes = wp.zeros_like(status.code)
    rows = {
        m: wp.array(ids, dtype=int, device=run.device) for m, ids in run.groups.items()
    }
    for k, x in proposal._leaves.items():
        if x.size:
            wp.launch(
                _check_kernel,
                x.shape[0],
                inputs=[x, rows[k[0]], codes],
                device=run.device,
            )
    status.record(codes, 11)
    for k, x in state._leaves.items():
        if x.size:
            wp.launch(
                _commit_kernel,
                x.shape,
                inputs=[
                    rows[k[0]],
                    status.code,
                    x,
                    proposal._leaves[k],
                    out._leaves[k],
                ],
                device=run.device,
            )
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
    buffers = (run.allocate_state(), run.allocate_state())
    for i in range(count + 1):
        if i:
            state, status = owner._advance(
                params, state, control, status, buffers[i % 2]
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
