# ruff: noqa: UP018
"""Warp stage combinations, rollback and sparse endpoint recording."""

from dataclasses import dataclass, field
from typing import Any

import warp as wp

from ...arrays import Control, Parameters, State
from ...integration import Continuation, Rollout
from ...integration.fixed import RK4_WEIGHTS
from .. import commands as submit
from ..mechanics.workspace import Workspace, allocate_workspace
from ..status import WarpStatus


@wp.kernel
def _add_rate_kernel(
    initial: wp.array2d[Any],
    scale: wp.float64,
    derivative: wp.array2d[Any],
    clock: bool,
    out: wp.array2d[Any],
) -> None:
    """Add a weighted rate to one state field.

    Args:
        initial: Original or partially accumulated field.
        scale: Time increment multiplied by the stage weight.
        derivative: Rate in group row order.
        clock: Use the unit time derivative.
        out: Private trial buffer, possibly the same as initial.

    Returns:
        None. Update one entry per thread.
    """
    world, column = wp.tid()
    rate = wp.float64(1.0)
    if not clock:
        rate = wp.float64(derivative[world, column])
    value = initial[world, column]
    out[world, column] = value + type(value)(scale * rate)


@wp.kernel
def _rk4_kernel(
    x: wp.array2d[Any],
    dt: wp.float64,
    a: wp.array2d[Any],
    b: wp.array2d[Any],
    c: wp.array2d[Any],
    d: wp.array2d[Any],
    out: wp.array2d[Any],
) -> None:
    """Apply the classical RK4 weights in one launch per field.

    Args:
        x: Initial field.
        dt: Full step duration.
        a: First derivative.
        b: Second derivative.
        c: Third derivative.
        d: Fourth derivative.
        out: Independent trial field.

    Returns:
        None. Store the proposed field in caller precision.
    """
    w, j = wp.tid()
    rate = (
        wp.float64(a[w, j])
        + wp.float64(2.0) * (wp.float64(b[w, j]) + wp.float64(c[w, j]))
        + wp.float64(d[w, j])
    ) / wp.float64(6.0)
    out[w, j] = x[w, j] + type(x[w, j])(dt * rate)


@dataclass
class _Stage:
    """Keep each derivative live until the final weighted sum."""

    status: WarpStatus
    codes: wp.array
    acceleration: wp.array | dict
    workspace: Workspace
    projection: dict = field(default_factory=dict)


@dataclass
class _StepStorage:
    """Private stage storage reused by both step directions."""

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


def advance(state, dt, stages, weights, *, elapsed, semi_implicit=False, out=None):
    """Compute the stage with model specific widths.

    Args:
        state: Last accepted state.
        dt: Full step duration.
        stages: Coupled derivatives available so far.
        weights: Coefficients for the current trial or final update.
        elapsed: Time offset from the initial state in seconds.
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
            if name == "time":
                submit.launch(
                    _add_rate_kernel,
                    x.shape,
                    inputs=[x, wp.float64(elapsed), x, True, y],
                    device=x.device,
                )
                continue
            values = []
            for stage in stages:
                rate = stage[i]
                if isinstance(rate, dict):
                    rate = rate[model]
                if semi_implicit and name == "q":
                    rate = fields[model, None, "v"]
                values.append(rate)
            if weights == RK4_WEIGHTS:
                # Preserve the single fused launch for the classical weights.
                submit.launch(
                    _rk4_kernel,
                    x.shape,
                    inputs=[x, wp.float64(dt), *values, y],
                    device=x.device,
                )
                continue
            # Accumulate nonzero terms in the private trial buffer. No extra
            # device storage or host reads are required for wider tableaux.
            source = x
            for weight, rate in zip(weights, values, strict=True):
                if weight:
                    submit.launch(
                        _add_rate_kernel,
                        x.shape,
                        inputs=[source, wp.float64(dt * weight), rate, False, y],
                        device=x.device,
                    )
                    source = y
            if source is x:
                submit.copy(y, x)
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
        submit.launch(
            _commit_kernel,
            len(ids),
            inputs=[rows, status.code, *fields[:8]],
            outputs=[*fields[8:], codes],
            device=run.device,
        )
    status.record(codes, 11)
    return out, status


class _PreparedRollout:
    """Keep two alternating steps and a single history layout per integrator."""

    def __init__(
        self, owner: Any, params: Parameters, state: State, control: Control | None
    ) -> None:
        """Bind a bounded number of commands regardless of rollout length.

        Args:
            owner: Fixed integrator owning this execution layout.
            params: Initial parameter views.
            state: Input field layout.
            control: Optional held command views.
        """
        run = owner.runtime
        self.tables = submit.FieldTables()
        self.status = run.status()
        self.codes = wp.empty_like(self.status.code)
        self.valid = wp.empty(run.num_worlds, dtype=bool, device=run.device)
        workspace = allocate_workspace(run, "forward_dynamics")

        def empty_state() -> State:
            """Allocate independent state fields.

            Returns:
                State with the caller's layout.
            """
            return State(
                run, {key: wp.empty_like(x) for key, x in state._leaves.items()}
            )

        def stage() -> _Stage:
            """Reserve one derivative with shared diagnostics and solve scratch.

            Returns:
                Stage with an independent acceleration for every model.
            """
            outputs = {m: wp.empty_like(state[m].v) for m in run.groups}
            return _Stage(
                self.status,
                self.codes,
                next(iter(outputs.values())) if len(outputs) == 1 else outputs,
                workspace,
            )

        num_stages = len(owner.weights)
        self.scratch = _StepStorage(
            tuple(stage() for _ in range(num_stages)),
            tuple(empty_state() for _ in range(num_stages)),
            {
                m: wp.array(rows, dtype=int, device=run.device)
                for m, rows in run.groups.items()
            },
        )
        self.states = (empty_state(), empty_state())
        self.steps = []
        for index, source in enumerate(self.states):
            with submit.prepare(self.tables) as calls:
                owner._advance(
                    params,
                    source,
                    control,
                    self.status,
                    self.states[1 - index],
                    scratch=self.scratch,
                )
            self.steps.append(calls)
        self.sample_count = 0
        self.finish = wp.launch(
            _valid_kernel,
            run.num_worlds,
            inputs=[self.status.code, self.valid],
            device=run.device,
            record_cmd=True,
        )

    def bind_history(self, count: int) -> None:
        """Bind both save directions once per output shape.

        Args:
            count: Number of requested samples per world.

        Returns:
            None. The save index is selected at execution time.
        """
        if self.sample_count == count:
            return
        self.samples = {
            k: wp.empty((x.shape[0], count, x.shape[1]), dtype=x.dtype, device=x.device)
            for k, x in self.states[0]._leaves.items()
        }
        self.saves = [
            [
                wp.launch(
                    _save_kernel,
                    x.shape,
                    inputs=[x, 0, self.samples[k]],
                    device=x.device,
                    record_cmd=True,
                )
                for k, x in state._leaves.items()
                if x.size
            ]
            for state in self.states
        ]
        self.sample_count = count

    def reset(
        self,
        params: Parameters,
        state: State,
        control: Control | None,
        valid: wp.array | None,
    ) -> None:
        """Load the current state, parameter views and restart eligibility.

        Args:
            params: Current physical inputs.
            state: Initial state or prior continuation.
            control: Held commands.
            valid: Optional continuation mask in global world order.

        Returns:
            None. Reset sticky diagnostics before applying the restart mask.
        """
        self.tables.refresh(params, control)
        for key, target in self.states[0]._leaves.items():
            source = state._leaves[key]
            if (
                source.shape != target.shape
                or source.dtype != target.dtype
                or source.device != target.device
            ):
                raise ValueError("State fields must match the prepared runtime")
            if target.size:
                wp.copy(target, source)
        self.status.clear()
        if valid is not None:
            self.codes.zero_()
            wp.launch(
                _resume_kernel,
                valid.size,
                inputs=[valid, self.codes],
                device=valid.device,
            )
            self.status.record(self.codes, 11)

    def execute(
        self, owner: Any, count: int, ids: tuple[int, ...]
    ) -> tuple[Rollout, WarpStatus]:
        """Advance to each sample and then to the requested endpoint.

        Args:
            owner: Integrator owning the returned continuation.
            count: Total number of steps.
            ids: Increasing sample indices including any initial sample.

        Returns:
            Independent history, continuation and diagnostic buffers.
        """
        run = owner.runtime
        self.bind_history(len(ids))
        step = 0
        for slot, stop in enumerate((*ids, count)):
            while step < stop:
                for launch in self.steps[step % 2]:
                    launch()
                step += 1
            if slot < len(ids):
                for command in self.saves[step % 2]:
                    command.set_param_at_index(1, slot)
                    command.launch()
        self.finish.launch()
        samples = {key: wp.clone(x) for key, x in self.samples.items()}
        times = {
            m: samples[m, None, "time"].reshape((len(rows), len(ids)))
            for m, rows in run.groups.items()
        }
        last = State(
            run, {k: wp.clone(x) for k, x in self.states[count % 2]._leaves.items()}
        )
        status = WarpStatus(
            *(
                wp.clone(x)
                for x in (
                    self.status.world_id,
                    self.status.code,
                    self.status.operation,
                    self.status.field,
                    self.status.step,
                    self.status.time,
                )
            )
        )
        return Rollout(
            next(iter(times.values())) if len(times) == 1 else times,
            State(run, samples),
            Continuation(owner, last, wp.clone(self.valid)),
        ), status


def rollout(owner, params, state, control, count, ids, valid):
    """Reuse typed launches for one integrator on its current thread and stream.

    Args:
        owner: Bound integrator.
        params: Physical parameters.
        state: Initial state.
        control: Constant command.
        count: Number of steps.
        ids: Selected endpoints.
        valid: Optional continuation mask.

    Returns:
        History, continuation and status with independent storage.
    """
    run = owner.runtime
    for data, cls in ((params, Parameters), (state, State), (control, Control)):
        if data is None and cls is Control:
            continue
        if not isinstance(data, cls):
            raise TypeError(f"Expected {cls.__name__}")
        if data.runtime is not run:
            raise ValueError("Operands must belong to this runtime")
    cache = owner._scratch
    stream = wp.get_stream(run.device) if run.device.is_cuda else None
    key = (stream, control is not None)
    if getattr(cache, "key", None) != key:
        cache.program = _PreparedRollout(owner, params, state, control)
        cache.key = key
    cache.program.reset(params, state, control, valid)
    return cache.program.execute(owner, count, ids)
