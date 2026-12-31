# ruff: noqa: UP018
"""Warp proposal validation, rollback and sparse endpoint recording."""

from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any

import warp as wp

from ...arrays import Control, Parameters, State
from ...constraints import is_unilateral
from ...integration import Continuation, Rollout
from ...status import OPERATION_IDS
from .. import groups
from ..mechanics.workspace import Workspace, allocate_step_workspace, runtime_workspace
from ..scheduling import commands as submit
from ..scheduling import run_sequence
from ..scheduling.cpu.capture import can_capture_cpu, capture_step
from ..scheduling.cpu.partitions import WorldPartition, world_ranges
from ..scheduling.cpu.workers import run_world_ranges
from ..scheduling.cuda.streams import current_stream
from ..status import WarpStatus


@dataclass
class _Stage:
    """Keep each derivative live until the final weighted sum.

    Args:
        status: World diagnostics for this stage.
        validation_codes: Per-world failure codes.
        acceleration: Native acceleration rows, grouped by model when needed.
        workspace: Private mechanical scratch for the stage.
        projection: Reusable actuation buffers by model.
        configuration_rates: Storage for configuration rates including quaternion rates.
    """

    status: WarpStatus
    validation_codes: wp.array
    acceleration: wp.array | dict
    workspace: Workspace
    projection: dict = field(default_factory=dict)
    configuration_rates: dict = field(default_factory=dict)


@dataclass
class _StepStorage:
    """Private stage storage reused by both step directions."""

    stages: tuple[_Stage, ...]
    trials: tuple[State, ...]
    world_ids: dict


@wp.func
def _finite_row(values: wp.array2d[Any], row: int, single_precision: bool) -> bool:
    """Check one continuous field before accepting the proposal.

    Args:
        values: Proposed state field.
        row: Model-local world index.
        single_precision: Require the result to fit in the public float32 state.

    Returns:
        Whether all entries are finite.
    """
    for column in range(values.shape[1]):  # noqa: SIM110 - Warp requires an explicit device loop.
        if not wp.isfinite(values[row, column]) or (
            single_precision and not wp.isfinite(wp.float32(values[row, column]))
        ):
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
        world_ids: Local to global row map.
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
    """
    row = wp.tid()
    world = world_ids[row]
    valid = (
        _finite_row(trial_q, row, single_precision)
        and _finite_row(trial_v, row, single_precision)
        and _finite_row(trial_actuator_state, row, single_precision)
        and _finite_row(trial_time, row, single_precision)
    )
    validation_codes[world] = wp.where(valid, 0, 1)
    if valid and status_codes[world] == 0:
        _copy_row(trial_q, out_q, row)
        _copy_row(trial_v, out_v, row)
        _copy_row(trial_actuator_state, out_actuator_state, row)
        _copy_row(trial_time, out_time, row)
    else:
        # Projection published the trial configuration before validation.
        # Use the same invalid key as a consumed entry, only for this row.
        if projected_configuration.shape[1] > 0:
            projected_configuration[row, 0] = wp.float64(wp.nan)
        _copy_row(q, out_q, row)
        _copy_row(v, out_v, row)
        _copy_row(actuator_state, out_actuator_state, row)
        _copy_row(time, out_time, row)


class _WorkingState(State):
    """Private integration state in the precision of the Warp mechanics kernels."""

    def _validate_leaf(self, value: wp.array, name: str) -> None:
        """Require double precision for every working field.

        Args:
            value: One native field.
            name: Field name for diagnostics.
        """
        self.runtime._ops.validate(self.runtime, value, name, dtype=wp.float64)


def working_state(state: State) -> State:
    """Allocate private state with the same precision as the mechanics solve.

    Args:
        state: Public state supplying field shapes and device.

    Returns:
        Independent double precision buffers for all integration fields.
    """
    return _WorkingState(
        state.runtime,
        {
            key: wp.empty(x.shape, dtype=wp.float64, device=x.device)
            for key, x in state._leaves.items()
        },
    )


@wp.kernel
def _convert_kernel(source: wp.array2d[Any], target: wp.array2d[Any]) -> None:
    """Convert a field at a rollout boundary.

    Args:
        source: Initial or final field.
        target: Independent destination on the same device.

    Returns:
        None. Store one converted scalar per thread.
    """
    i, j = wp.tid()
    target[i, j] = type(target[i, j])(source[i, j])


def copy_state(
    source: State, target: State, *, conversions: dict | None = None
) -> None:
    """Transfer the state between public and private storage.

    Args:
        source: State in either precision.
        target: Independent buffers with the same layout.
        conversions: Optional rollout cache of conversion commands. Each command
            binds a private field and refreshes its public operand on every call.

    Returns:
        None. Queue field transfers on the active stream.
    """
    for key, x in source._leaves.items():
        y = target._leaves[key]
        source._validate_leaf(x, key[-1])
        if x.shape != y.shape or x.device != y.device:
            raise ValueError("State fields must match the prepared runtime")
        if x.size:
            if x.dtype == y.dtype:
                submit.copy(y, x)
            elif conversions is None:
                submit.launch(_convert_kernel, x.shape, inputs=[x, y], device=x.device)
            else:
                # Each private buffer has a fixed address for the lifetime of
                # this rollout. The caller can replace the public state.
                index = 0 if x.dtype == wp.float32 else 1
                pair = (x, y)
                slot = (index, pair[1 - index].ptr)
                command = conversions.get(slot)
                if command is None:
                    command = wp.launch(
                        _convert_kernel,
                        x.shape,
                        inputs=list(pair),
                        device=x.device,
                        record_cmd=True,
                    )
                    conversions[slot] = command
                else:
                    command.set_param_at_index(index, pair[index])
                command.launch()


@wp.kernel
def _save_kernel(x: wp.array2d[Any], slot: int, history: wp.array3d[Any]):
    """Save one field at an accepted endpoint.

    Args:
        x: Current state.
        slot: Save index.
        history: Output storage.
    """
    w, j = wp.tid()
    history[w, slot, j] = type(history[w, slot, j])(x[w, j])


@wp.kernel
def _valid_kernel(validation_codes: wp.array[int], valid: wp.array[bool]):
    """Mark successful endpoints.

    Args:
        validation_codes: Status of each world.
        valid: Continuation mask.
    """
    w = wp.tid()
    valid[w] = validation_codes[w] == 0


@wp.kernel
def _resume_kernel(
    valid: wp.array[bool], world_ids: wp.array[int], validation_codes: wp.array[int]
) -> None:
    """Validate restart eligibility.

    Args:
        valid: Checkpoint mask in global order.
        world_ids: Global world index for each local row.
        validation_codes: World status.
    """
    w = wp.tid()
    if not valid[world_ids[w]]:
        validation_codes[w] = 1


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
        state._validate_leaf(dest, "out")
        if dest.shape != x.shape or (x.size and dest.ptr in used):
            raise ValueError("Expected independent state output")
        used.add(dest.ptr)
    validation_codes = (
        wp.empty_like(status.code)
        if scratch is None
        else scratch.stages[0].validation_codes
    )
    projected = (
        submit.current_tables().projected_inertia if run.has_constraints else None
    )
    configuration = (
        projected.dynamics_workspace.projected_configuration
        if projected is not None
        else None
    )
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
            inputs=[
                rows,
                status.code,
                run.dtype == "float32",
                configuration,
                *fields[:8],
            ],
            outputs=[*fields[8:], validation_codes],
            device=run.device,
        )
    status.record(validation_codes, OPERATION_IDS["fixed_step"])
    return out, status


def allocate_step_storage(
    integrator: Any, state: State, status: WarpStatus, validation_codes: wp.array
) -> _StepStorage:
    """Allocate one set of trial and stage buffers for sequential launches.

    Args:
        integrator: Fixed integrator.
        state: State layout.
        status: Sticky diagnostics.
        validation_codes: Temporary validation results.

    Returns:
        Private integration scratch with shared mechanical workspace.
    """
    run = integrator.runtime
    workspace = allocate_step_workspace(integrator)

    def empty_state() -> State:
        """Allocate independent state fields.

        Returns:
            State with the caller's layout.
        """
        return type(state)(
            run, {key: wp.empty_like(x) for key, x in state._leaves.items()}
        )

    def stage() -> _Stage:
        """Reserve one derivative with shared diagnostics and solve scratch.

        Returns:
            Stage with an independent acceleration for every model.
        """
        outputs = {m: wp.empty_like(state[m].v) for m in run.groups}
        return _Stage(
            status,
            validation_codes,
            next(iter(outputs.values())) if len(outputs) == 1 else outputs,
            workspace,
        )

    return _StepStorage(
        tuple(stage() for _ in range(integrator.operator.rate_count)),
        tuple(empty_state() for _ in range(integrator.operator.trial_count)),
        {
            m: wp.array(rows, dtype=int, device=run.device)
            for m, rows in run.groups.items()
        },
    )


def step_index(step: int, num_bindings: int) -> int:
    """Select a bound step for alternating input and output buffers.

    Args:
        step: Zero-based time step.
        num_bindings: A third binding reuses the first buffer after projection.

    Returns:
        Binding zero at entry, then alternating reverse and forward bindings.
    """
    if step == 0 or num_bindings < 3:
        return step % 2
    return 1 if step % 2 else 2


class _StepSequence:
    """Bind entry and alternating steps to a layout or a CPU partition."""

    def __init__(
        self,
        integrator: Any,
        params: Parameters,
        control: Control | None,
        states: tuple[State, State],
        status: WarpStatus,
        validation_codes: wp.array,
        partition: WorldPartition | None,
        capture_cpu: bool,
    ) -> None:
        """Bind private scratch to the selected rows of the rollout buffers.

        Args:
            integrator: Integration method and step size.
            params: Physical fields for the layout.
            control: Optional held commands.
            states: Alternating working buffers.
            status: Sticky per-world diagnostics.
            validation_codes: Step acceptance flags.
            partition: CPU rows owned by this worker, or None for the whole layout.
            capture_cpu: Record CPU graphs when outside tape and graph recording.

        Returns:
            None. Bind step directions to this sequence.
        """
        self.partition = partition
        if partition is not None:
            integrator = replace(integrator, runtime=partition.runtime)
            params = partition.view(params)
            control = partition.view(control) if control is not None else None
            states = (partition.view(states[0]), partition.view(states[1]))
            rows = partition.rows
            status = WarpStatus(
                *(
                    x[rows]
                    for x in (
                        status.world_id,
                        status.code,
                        status.operation,
                        status.field,
                        status.step,
                        status.time,
                    )
                )
            )
            validation_codes = validation_codes[rows]
        self.states = states
        self.status = status
        self.validation_codes = validation_codes
        run = integrator.runtime
        self.tables = submit.FieldTables()
        if run.has_constraints:
            self.tables.frame_configurations = {}
        self.scratch = allocate_step_storage(
            integrator, self.states[0], self.status, self.validation_codes
        )
        if (
            run.has_constraints
            and len(run.groups) == 1
            and self.states[0].v.shape[1] > 1
            and not any(map(is_unilateral, run.constraint_owners[run.models[0]]))
        ):
            model = run.models[0]
            workspace = self.scratch.stages[0].workspace
            group = workspace.groups[model]
            if not group.coupled_blocks:
                physical = runtime_workspace(run, "forward_dynamics").groups[model]
                self.tables.projected_inertia = (
                    physical.physical_inertia.bind_projection(None)
                )
                # Substitution must read the same accumulated columns as
                # factorization. Bind the entire stage, including the row solves.
                bound = replace(
                    workspace,
                    groups={
                        model: group.bind_projection(self.tables.projected_inertia)
                    },
                )
                for stage in self.scratch.stages:
                    stage.workspace = bound
        self.steps = []
        # Only the first step consumes caller data. Later inputs have already
        # passed endpoint projection with these parameters and tolerances.
        for index in (0, 1, 0) if run.has_constraints else (0, 1):
            source = self.states[index]
            with submit.prepare(self.tables) as calls:
                integrator._advance(
                    params,
                    source,
                    control,
                    self.status,
                    self.states[1 - index],
                    scratch=self.scratch,
                    projected=source if run.has_constraints and self.steps else None,
                )
            self.steps.append(
                capture_step(calls) if capture_cpu else partial(run_sequence, calls)
            )

    def refresh(self, params: Parameters, control: Control | None) -> None:
        """Update the addresses read by all directions of this sequence.

        Args:
            params: Current layout parameters.
            control: Current held commands.

        Returns:
            None. Refresh field tables before replay.
        """
        if self.partition is not None:
            params = self.partition.view(params)
            control = self.partition.view(control) if control is not None else None
        self.tables.refresh(params, control)

    def bind_history(self, samples: dict) -> None:
        """Prepare sample writes into disjoint rows of the output.

        Args:
            samples: Shared history buffers by field.

        Returns:
            None. Retain the bound save operations.
        """
        self.samples = (
            samples
            if self.partition is None
            else {k: self.partition.array(x) for k, x in samples.items()}
        )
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

    def advance(self, count: int, ids: tuple[int, ...]) -> None:
        """Advance these worlds through the entire sample schedule.

        Args:
            count: Total number of steps.
            ids: Ordered sample indices.

        Returns:
            None. Write samples and update the alternating state buffers.
        """
        step = 0
        for slot, stop in enumerate((*ids, count)):
            while step < stop:
                self.steps[step_index(step, len(self.steps))]()
                step += 1
            if slot < len(ids):
                for command in self.saves[step % 2]:
                    command.set_param_at_index(1, slot)
                    command.launch()


class _PreparedRollout:
    """Prepare the entry and alternating steps with a shared history layout."""

    def __init__(
        self, integrator: Any, params: Parameters, state: State, control: Control | None
    ) -> None:
        """Bind a bounded number of commands regardless of rollout length.

        Args:
            integrator: Fixed integrator owning this execution layout.
            params: Initial parameter views.
            state: Input field layout.
            control: Optional held command views.

        Returns:
            None. Bind one sequence per independent range.
        """
        run = integrator.runtime
        self.status = run.status()
        self.validation_codes = wp.empty_like(self.status.code)
        self.conversions = {}
        self.states = (working_state(state), working_state(state))
        self.output_dtype = getattr(wp, run.dtype)
        capture_cpu = can_capture_cpu(run.device)
        self.pool = run._cpu_pool if capture_cpu else None
        partitions = (
            (None,)
            if self.pool is None
            else tuple(
                WorldPartition(run, rows)
                for rows in world_ranges(run.num_worlds, run.num_threads)
            )
        )
        self.sequences = tuple(
            _StepSequence(
                integrator,
                params,
                control,
                self.states,
                self.status,
                self.validation_codes,
                part,
                capture_cpu,
            )
            for part in partitions
        )
        self.sample_count = 0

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
            k: wp.empty(
                (x.shape[0], count, x.shape[1]),
                dtype=self.output_dtype,
                device=x.device,
            )
            for k, x in self.states[0]._leaves.items()
        }
        for sequence in self.sequences:
            sequence.bind_history(self.samples)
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
        for sequence in self.sequences:
            sequence.refresh(params, control)
        copy_state(state, self.states[0], conversions=self.conversions)
        self.status.clear()
        if valid is not None:
            self.validation_codes.zero_()
            wp.launch(
                _resume_kernel,
                self.validation_codes.size,
                inputs=[valid, self.status.world_id, self.validation_codes],
                device=valid.device,
            )
            self.status.record(self.validation_codes, OPERATION_IDS["fixed_step"])

    def execute(
        self, integrator: Any, count: int, ids: tuple[int, ...]
    ) -> tuple[State, State]:
        """Advance to each sample and then to the requested endpoint.

        Args:
            integrator: Integrator for this execution layout.
            count: Total number of steps.
            ids: Increasing sample indices including any initial sample.

        Returns:
            Independent saved samples and endpoint state for this layout.
        """
        run = integrator.runtime
        self.bind_history(len(ids))
        if self.pool is None:
            self.sequences[0].advance(count, ids)
        else:
            run_world_ranges(
                self.pool,
                [partial(sequence.advance, count, ids) for sequence in self.sequences],
            )
        samples = State(run, {k: wp.clone(x) for k, x in self.samples.items()})
        last = State(
            run,
            {
                k: wp.empty(x.shape, dtype=self.output_dtype, device=x.device)
                for k, x in self.states[count % 2]._leaves.items()
            },
        )
        copy_state(self.states[count % 2], last, conversions=self.conversions)
        return samples, last


def _grouped_rollout(
    integrator: Any,
    params: Parameters,
    state: State,
    control: Control | None,
    count: int,
    ids: tuple[int, ...],
    valid: wp.array | None,
) -> tuple[State, State]:
    """Pack once per layout and restore model views after the final step.

    Args:
        integrator: Integrator for the original world order.
        params: Physical parameters by model.
        state: Initial state or continuation.
        control: Optional held commands by model.
        count: Number of integration steps.
        ids: Selected sample indices.
        valid: Optional global continuation mask.

    Returns:
        Saved samples and endpoint state indexed by the original models.
    """
    histories, endpoints = {}, {}
    for group, local in integrator._scratch.layouts:
        packed_params = group.pack(params, reuse=True)
        packed_state = group.pack(state, reuse=True)
        packed_control = (
            group.pack(control, reuse=True) if control is not None else None
        )
        if not hasattr(local._scratch, "rollout"):
            local._scratch.rollout = _PreparedRollout(
                local, packed_params, packed_state, packed_control
            )
        prepared = local._scratch.rollout
        prepared.reset(packed_params, packed_state, packed_control, valid)
        history, endpoint = prepared.execute(local, count, ids)
        histories.update(groups.split(group, history))
        endpoints.update(groups.split(group, endpoint))
        groups.transfer_status(
            prepared.status, integrator._scratch.status, gather=False
        )
    return groups.combine(integrator.runtime, histories), groups.combine(
        integrator.runtime, endpoints
    )


def rollout(
    integrator: Any,
    params: Parameters,
    state: State,
    control: Control | None,
    count: int,
    ids: tuple[int, ...],
    valid: wp.array | None,
) -> tuple[Rollout, WarpStatus]:
    """Reuse typed launches for one integrator on its current thread and stream.

    Args:
        integrator: Bound integrator.
        params: Physical parameters.
        state: Initial state.
        control: Constant command.
        count: Number of steps.
        ids: Selected endpoints.
        valid: Optional continuation mask.

    Returns:
        History, continuation and status with independent storage.
    """
    run = integrator.runtime
    for data, cls in ((params, Parameters), (state, State), (control, Control)):
        if data is None and cls is Control:
            continue
        if not isinstance(data, cls):
            raise TypeError(f"Expected {cls.__name__}")
        if data.runtime is not run:
            raise ValueError("Operands must belong to this runtime")
    if valid is not None and (
        valid.shape != (run.num_worlds,)
        or valid.dtype != wp.bool
        or valid.device != run.device
    ):
        raise ValueError(
            "Expected one continuation flag per world on the runtime device"
        )
    cache = integrator._scratch
    stream = current_stream(run.device)
    key = (stream, control is not None, can_capture_cpu(run.device))
    if getattr(cache, "key", None) != key:
        if groups.can_group(run) or (
            can_capture_cpu(run.device) and len(run.groups) > 1
        ):
            cache.layouts = [
                (g, replace(integrator, runtime=g.runtime))
                for g in groups.partition(run)
            ]
            cache.status = run.status()
        else:
            cache.layouts = ()
            cache.rollout = _PreparedRollout(integrator, params, state, control)
            cache.status = cache.rollout.status
        cache.valid = wp.empty(run.num_worlds, dtype=bool, device=run.device)
        cache.finish = wp.launch(
            _valid_kernel,
            run.num_worlds,
            inputs=[cache.status.code, cache.valid],
            device=run.device,
            record_cmd=True,
        )
        cache.key = key
    if cache.layouts:
        samples, last = _grouped_rollout(
            integrator, params, state, control, count, ids, valid
        )
    else:
        cache.rollout.reset(params, state, control, valid)
        samples, last = cache.rollout.execute(integrator, count, ids)
    cache.finish.launch()
    times = {
        m: samples._leaves[m, None, "time"].reshape((len(rows), len(ids)))
        for m, rows in run.groups.items()
    }
    status = WarpStatus(
        *(
            wp.clone(x)
            for x in (
                cache.status.world_id,
                cache.status.code,
                cache.status.operation,
                cache.status.field,
                cache.status.step,
                cache.status.time,
            )
        )
    )
    return Rollout(
        next(iter(times.values())) if len(times) == 1 else times,
        samples,
        Continuation(integrator, last, wp.clone(cache.valid)),
    ), status
