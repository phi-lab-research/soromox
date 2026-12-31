"""Prepare fixed Warp commands before optional CUDA graph capture."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from typing import Any

import warp as wp

from ..arrays import Control, Data, Parameters, State
from ..derivatives import InputCotangents, Linearization
from ..integration.fixed import FixedStepIntegrator
from ..runtime import ModelRuntime
from . import commands, groups
from .integration.fixed import (
    allocate_step_storage,
    copy_state,
    step_index,
    working_state,
)
from .status import WarpStatus


@wp.kernel
def _stamp_kernel(
    ids: wp.array[int],
    clocks: wp.array2d[Any],
    codes: wp.array[int],
    steps: wp.array[int],
    times: wp.array[wp.float64],
    counts: wp.array[int],
) -> None:
    """Mark the first failed step using the last accepted clock.

    Args:
        ids: Global world rows.
        clocks: Input state times.
        codes: Sticky error codes.
        steps: First failed step, starting at zero.
        times: First failure time.
        counts: Step count since the most recent status clear.

    Returns:
        None. Each thread updates a distinct diagnostic row.
    """
    row = wp.tid()
    world = ids[row]
    if codes[world] != 0 and steps[world] < 0:
        steps[world] = counts[world]
        times[world] = wp.float64(clocks[row, 0])
    counts[world] += 1


def _arrays(value: Any) -> Iterator[wp.array]:
    """Visit native leaves whose addresses are embedded in commands.

    Args:
        value: Operand, result or diagnostic tree.

    Returns:
        An iterator over native fields in binding order.
    """
    if isinstance(value, wp.array):
        yield value
    elif isinstance(value, Data):
        yield from value._leaves.values()
    elif isinstance(value, (InputCotangents, WarpStatus)):
        yield from _arrays(vars(value))
    elif isinstance(value, dict):
        for part in value.values():
            yield from _arrays(part)
    elif isinstance(value, tuple):
        for part in value:
            yield from _arrays(part)


class BoundOperation:
    """Own the operands, stream, scratch and launch commands of one operation."""

    def __init__(
        self,
        runtime: ModelRuntime,
        calls: list[Callable],
        tables: commands.FieldTables,
        inputs: Any,
        out: Any,
        *,
        status: WarpStatus | None = None,
        record: Linearization | None = None,
        integrator: FixedStepIntegrator | None = None,
    ) -> None:
        """Retain all buffers used by a prepared operation.

        Args:
            runtime: Owning Warp runtime.
            calls: Launch sequence in execution order.
            tables: Indirect field descriptors and scratch owners.
            inputs: Fixed parameter, state or seed storage.
            out: Independent destination.
            status: Shared diagnostics for a step.
            record: Open linearization for a derivative product.
            integrator: Bound method and duration for a step.

        Returns:
            None. Retain references until the binding is released.
        """
        self.runtime = runtime
        self._calls = tuple(calls)
        self._tables = tables
        self.inputs = inputs
        self.out = out
        self.status = status
        self._record = record
        self._integrator = integrator
        self._stream = wp.get_stream(runtime.device) if runtime.device.is_cuda else None
        self._addresses = self._signature()
        self._warm = False

    def _signature(self) -> tuple:
        """Identify all fixed buffers.

        Returns:
            Device addresses, dimensions, strides and dtypes.
        """
        # Keep one flat signature. Large batches otherwise create thousands
        # of short-lived tuples on every launch and trigger cyclic collection.
        signature = []
        for x in _arrays((self.inputs, self.out, self.status)):
            signature.extend((x.ptr, x.shape, x.strides, x.dtype, x.device))
        return tuple(signature)

    def _validate(self) -> None:
        """Reject stale streams, closed products and replaced arrays.

        Returns:
            None. Raise before submitting invalid commands.
        """
        self.runtime._check_live()
        if self._record is not None and self._record._push is None:
            raise RuntimeError("Linearization closed")
        if (
            self._stream is not None
            and wp.get_stream(self.runtime.device) != self._stream
        ):
            raise RuntimeError("Use the stream selected at binding")
        if self._signature() != self._addresses:
            raise RuntimeError("Bound array storage changed")

    def launch(self) -> Any:
        """Run the prepared commands in order without resetting diagnostics.

        Returns:
            The bound destination on the current stream.
        """
        self._validate()
        for call in self._calls:
            call()
        return self.out

    def warmup(self) -> Any:
        """Clear diagnostics and execute once before capture.

        Returns:
            The destination after one real evaluation.
        """
        self._validate()
        if self.status is not None:
            self.status.clear()
        for call in self._calls:
            call()
        if self.status is not None:
            self.status.raise_if_failed()
        self._warm = True
        return self.out

    def is_graphable(self) -> bool:
        """Check device, warmup and current storage.

        Returns:
            Whether these commands are ready for CUDA capture.
        """
        try:
            self._validate()
        except RuntimeError:
            return False
        return self._warm and self._stream is not None

    def capture(self, *following: "BoundOperation") -> "CudaGraph":
        """Capture a sequence with one diagnostic reset per replay.

        Args:
            *following: Successive operations on the same runtime and stream.

        Returns:
            A graph retaining its bindings with checks before each replay.

        Raises:
            RuntimeError: If capture requirements are not met.
        """
        return self._capture_cuda_graph((self, *following), continue_in_place=False)

    def _capture_cuda_graph(
        self, operations: tuple["BoundOperation", ...], *, continue_in_place: bool
    ) -> "CudaGraph":
        """Check dependencies and record the sequence in a CUDA graph.

        Args:
            operations: Commands in execution order.
            continue_in_place: Copy an odd endpoint back to the entry buffer.

        Returns:
            Captured sequence with a stable destination.
        """
        if self.status is not None:
            for previous, current in zip(operations, operations[1:]):
                if current.status is None or current.inputs[1] is not previous.out:
                    raise ValueError("Each step must consume the preceding output")
                if (
                    current._integrator.dt,
                    current._integrator.operator,
                    current._integrator.projection_max_iterations,
                    current._integrator.projection_tolerance,
                ) != (
                    self._integrator.dt,
                    self._integrator.operator,
                    self._integrator.projection_max_iterations,
                    self._integrator.projection_tolerance,
                ):
                    raise ValueError(
                        "Use the same integration method and dt with matching projection settings"
                    )
        for op in dict.fromkeys(operations):
            if (
                op.runtime is not self.runtime
                or op.status is not self.status
                or not op.is_graphable()
            ):
                raise RuntimeError(
                    "Warm all operations on one CUDA runtime with shared status"
                )
        with wp.ScopedCapture(stream=self._stream) as capture:
            if self.status is not None:
                self.status.clear()
            for op in operations:
                for call in op._calls:
                    call()
            if continue_in_place and operations[-1].out is not self.inputs[1]:
                for key, x in self.inputs[1]._leaves.items():
                    if x.size:
                        wp.copy(x, operations[-1].out._leaves[key])
        return CudaGraph(operations, capture.graph, continue_in_place)


@dataclass(frozen=True)
class CudaGraph:
    """A CUDA graph and its live bindings.

    Args:
        operations: Commands in graph order.
        graph: Native captured graph.
        continue_in_place: Return the entry state after a complete advance.
    """

    operations: tuple[BoundOperation, ...]
    graph: Any
    continue_in_place: bool = False

    def launch(self) -> Any:
        """Validate addresses and submit a single CUDA graph.

        Returns:
            Accepted entry state for consecutive steps or the last destination.
        """
        for op in dict.fromkeys(self.operations):
            op._validate()
        wp.capture_launch(self.graph, stream=self.operations[0]._stream)
        return (
            self.operations[0].inputs[1]
            if self.continue_in_place
            else self.operations[-1].out
        )


def bind(
    owner: FixedStepIntegrator,
    params: Parameters,
    state: State,
    control: Control | None,
    out: State,
    status: WarpStatus,
    *,
    entry_projected: bool = False,
) -> BoundOperation:
    """Prepare one integration step on the current Warp stream.

    Args:
        owner: Fixed integration method and duration.
        params: Device parameter fields.
        state: Current state.
        control: Constant commands or zero.
        out: Independent state storage.
        status: Caller-owned sticky diagnostics.
        entry_projected: Reuse the accepted state of a preceding captured step.

    Returns:
        Commands ready for direct launch or warmup and capture.
    """
    run = owner.runtime
    if (
        not isinstance(status, WarpStatus)
        or status.code.shape != (run.num_worlds,)
        or status.code.device != run.device
    ):
        raise ValueError("Expected runtime status buffers")
    if not isinstance(state, State) or state.runtime is not run:
        raise ValueError("Expected state from this runtime")
    if not isinstance(out, State) or out.runtime is not run:
        raise ValueError("Supply an independent output state on this runtime")
    if not hasattr(status, "_counts"):
        status._counts = wp.zeros_like(status.code)
    run._check_live()
    if (
        not isinstance(params, Parameters)
        or params.runtime is not run
        or (
            control is not None
            and (not isinstance(control, Control) or control.runtime is not run)
        )
    ):
        raise ValueError("Supply parameters and control from this runtime")
    tables = commands.FieldTables()
    with commands.prepare(tables) as calls:
        if groups.can_group(run):
            _bind_groups(owner, params, state, control, out, status, entry_projected)
        else:
            scratch = allocate_step_storage(
                owner, state, status, wp.empty_like(status.code)
            )
            commands.retain(scratch)
            owner._advance(
                params,
                state,
                control,
                out=out,
                scratch=scratch,
                projected=state if entry_projected else None,
            )
            for model, ids in scratch.world_ids.items():
                _stamp(status, ids, state[model].time)
    return BoundOperation(
        run,
        calls,
        tables,
        (params, state, control),
        out,
        status=status,
        integrator=owner,
    )


def _stamp(status: WarpStatus, ids: wp.array, clocks: wp.array) -> None:
    """Record the input clock of the first failed step.

    Args:
        status: Global diagnostic buffers.
        ids: Original world IDs in input row order.
        clocks: Time at the start of each local step.

    Returns:
        None. Increment the global step counters once per world.
    """
    commands.launch(
        _stamp_kernel,
        ids.size,
        inputs=[ids, clocks, status.code, status.step, status.time, status._counts],
        device=ids.device,
    )


def _bind_groups(
    owner: FixedStepIntegrator,
    params: Parameters,
    state: State,
    control: Control | None,
    out: State,
    status: WarpStatus,
    entry_projected: bool,
) -> None:
    """Bind one step per compatible layout and preserve global diagnostics.

    Args:
        owner: Fixed integration rule and runtime.
        params: Physical fields read on each replay.
        state: Accepted state in model order.
        control: Commands read on each replay.
        out: Independent destination in model order.
        status: Sticky diagnostics shared by consecutive steps.
        entry_projected: Whether an earlier step accepted the packed input.

    Returns:
        None. Append transfers and integration commands to the current binding.
    """
    run = owner.runtime
    used = {x.ptr for x in state._leaves.values() if x.size}
    for key, source in state._leaves.items():
        dest = out._leaves[key]
        state._validate_leaf(dest, "out")
        if dest.shape != source.shape or (dest.size and dest.ptr in used):
            raise ValueError("Expected independent state output")
        used.add(dest.ptr)
    for group in groups.partition(run):
        local = group.runtime
        solver = replace(owner, runtime=local)
        diagnostics = local.status()
        groups.transfer_status(diagnostics, status, gather=True)
        physical = group.pack(params, reuse=True)
        current = group.pack(state, reuse=True)
        command = group.pack(control, reuse=True) if control is not None else None
        packed = len(group.spans) > 1
        dest = (
            type(current)(
                local, {key: wp.empty_like(x) for key, x in current._leaves.items()}
            )
            if packed
            else group.pack(out)
        )
        scratch = allocate_step_storage(
            solver, current, diagnostics, wp.empty_like(diagnostics.code)
        )
        commands.retain((scratch, current, dest, physical, command, diagnostics))
        solver._advance(
            physical,
            current,
            command,
            out=dest,
            scratch=scratch,
            projected=current if entry_projected else None,
        )
        if packed:
            group.pack(out, reverse=dest, write_back=True)
        groups.transfer_status(diagnostics, status, gather=False)
        _stamp(status, diagnostics.world_id, current.time)


def bind_product(linear: Linearization, mode: str, **seeds: Any) -> BoundOperation:
    """Prepare repeated products at a fixed linearization point.

    Args:
        linear: Open Warp recording.
        mode: Requested "jvp" or "vjp".
        **seeds: Input directions for a JVP or a single seed for a VJP.

    Returns:
        A bound product with reusable destination buffers.
    """
    if mode not in ("jvp", "vjp") or linear._runtime.backend != "warp":
        raise ValueError("Expected a Warp jvp or vjp")
    tables = commands.FieldTables()
    with commands.prepare(tables) as calls:
        result = linear.jvp(**seeds) if mode == "jvp" else linear.vjp(**seeds)
    return BoundOperation(linear._runtime, calls, tables, seeds, result, record=linear)


def _prepare_cuda_capture_restore(
    state: State, backups: commands.FieldTables
) -> tuple[Callable, ...]:
    """Save the entry state before warming the second step direction.

    Args:
        state: Input buffers reused as destinations during warmup.
        backups: Owner of the temporary state buffers and restore descriptors.

    Returns:
        Commands to restore all input fields, including after failed warmup.
    """
    run = state.runtime
    packed = []
    single = set(run.groups)
    if groups.can_group(run):
        for group in groups.partition(run):
            if len(group.spans) > 1:
                packed.append((group, group.pack(state)))
                single.difference_update(group.spans)
    copies = [
        (x, wp.clone(x))
        for (model, _, _), x in state._leaves.items()
        if model in single and x.size
    ]
    with commands.prepare(backups) as restore:
        for group, saved in packed:
            group.pack(state, reverse=saved, write_back=True)
        for dest, source in copies:
            commands.copy(dest, source)
    return tuple(restore)


def capture_cuda_steps(
    owner: FixedStepIntegrator,
    params: Parameters,
    state: State,
    control: Control | None,
    steps: int,
    status: WarpStatus,
) -> CudaGraph:
    """Warm alternating buffers and restore the initial state before capture.

    Args:
        owner: Fixed method and duration.
        params: Bound parameters.
        state: Entry and accepted state.
        control: Held commands.
        steps: Number of steps per submission.
        status: Diagnostics shared by both directions.

    Returns:
        A graph that continues from the last accepted state on each launch.
    """
    owner.runtime._check_live()
    if not isinstance(state, State) or state.runtime is not owner.runtime:
        raise ValueError("Expected state from this runtime")
    public = state
    if owner.runtime.dtype == "float32":
        state = working_state(public)
        copy_state(public, state)
    scratch = type(state)(
        owner.runtime, {k: wp.empty_like(x) for k, x in state._leaves.items()}
    )
    forward = bind(owner, params, state, control, out=scratch, status=status)
    bindings = [forward]
    if steps > 1:
        bindings.append(
            bind(
                owner,
                params,
                scratch,
                control,
                out=state,
                status=status,
                entry_projected=owner.runtime.has_constraints,
            )
        )
    if steps > 2 and owner.runtime.has_constraints:
        bindings.append(
            bind(
                owner,
                params,
                state,
                control,
                out=scratch,
                status=status,
                entry_projected=True,
            )
        )
    # Prepare all restore commands before warmup can overwrite the input.
    backups = commands.FieldTables()
    restore = (
        _prepare_cuda_capture_restore(state, backups)
        if steps > 1 and public is state
        else ()
    )
    try:
        for operation in bindings:
            operation.warmup()
    finally:
        for call in restore:
            call()
        status.clear()
    sequence = tuple(bindings[step_index(i, len(bindings))] for i in range(steps))
    if public is state:
        return forward._capture_cuda_graph(sequence, continue_in_place=True)
    # Keep the user buffers at the graph boundary. Replay must read edits
    # to the original state and validate the original storage addresses.
    tables = commands.FieldTables()
    with commands.prepare(tables) as calls:
        commands.retain(bindings)
        copy_state(public, state)
        for operation in sequence:
            calls.extend(operation._calls)
        copy_state(sequence[-1].out, public)
    bound = BoundOperation(
        owner.runtime,
        calls,
        tables,
        (params, public, control),
        public,
        status=status,
        integrator=owner,
    )
    # The step kernels were warmed above and both casts are bound.
    bound._warm = True
    return bound._capture_cuda_graph((bound,), continue_in_place=True)
