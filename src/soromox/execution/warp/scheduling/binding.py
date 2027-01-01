"""Prepare fixed Warp commands before optional CUDA graph capture."""

from collections.abc import Callable, Iterator
from dataclasses import replace
from threading import get_ident
from typing import Any

import warp as wp

from ...arrays import Control, Data, Parameters, State
from ...derivatives import InputCotangents, Linearization
from ...integration.fixed import FixedStepIntegrator
from ...mechanics import TERM_NAMES, DynamicsTerms
from ...runtime import ModelRuntime
from .. import groups
from ..integration.fixed import (
    allocate_step_storage,
)
from ..scheduling.cuda.streams import current_stream
from ..status import WarpStatus
from . import commands
from .cuda.graph import CudaGraph
from .queries import retain_for_capture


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
    elif isinstance(value, DynamicsTerms):
        for key in TERM_NAMES:
            yield getattr(value, key)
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
        self._stream = current_stream(runtime.device)
        self._thread = get_ident()
        self._owners = tuple(_arrays((inputs, out, status)))
        self._addresses = self._signature()
        self._warm = False

    def _signature(self) -> tuple:
        """Identify all fixed buffers.

        Returns:
            Output keys, input field keys and the ordered buffer signature.
        """
        return (
            tuple(self.out) if isinstance(self.out, dict) else None,
            tuple(tuple(d._leaves) for d in self.inputs if isinstance(d, Data)),
            commands.buffer_signature(_arrays((self.inputs, self.out, self.status))),
        )

    def _remap_input_owners(self, mapping: dict[tuple, tuple]) -> None:
        """Translate captured field owners when rebinding a step to a new model.

        Args:
            mapping: Original model and entity pairs mapped to compatible replacements.

        Returns:
            None. Preserve the captured field order and all buffer addresses.
        """
        output_keys, input_keys, buffers = self._addresses
        remapped = tuple(
            tuple((*mapping[model, entity], field) for model, entity, field in keys)
            for keys in input_keys
        )
        self._addresses = output_keys, remapped, buffers

    def _validate(self) -> None:
        """Reject stale streams, closed products and replaced arrays.

        Returns:
            None. Raise before submitting invalid commands.
        """
        self.runtime._check_live()
        if self._thread != get_ident():
            raise RuntimeError("Use the thread selected at binding")
        if (
            self._integrator is None
            and self._record is None
            and self.runtime.device.runtime.tape is not None
        ):
            raise RuntimeError("Use the ordinary query to record a Warp tape")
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
        if self.runtime.device.is_capturing:
            retain_for_capture(self.runtime.device, self)
        for call in self._calls:
            call()
        return self.out

    def warmup(self) -> Any:
        """Reset step diagnostics and execute once before capture.

        Returns:
            The destination after one real evaluation.
        """
        self._validate()
        if self.runtime.device.is_capturing:
            raise RuntimeError("Warm up before capture")
        if self._integrator is not None:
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
        """Capture a sequence with one diagnostic reset for integration steps.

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
        if any(
            (op._integrator is None) != (self._integrator is None) for op in operations
        ):
            raise ValueError(
                "Capture integration steps separately from standalone queries"
            )
        if self._integrator is not None:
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
            if self._integrator is not None:
                self.status.clear()
            for op in operations:
                for call in op._calls:
                    call()
            if continue_in_place and operations[-1].out is not self.inputs[1]:
                for key, x in self.inputs[1]._leaves.items():
                    if x.size:
                        wp.copy(x, operations[-1].out._leaves[key])
        return CudaGraph(operations, capture.graph, continue_in_place)


def bind_terms(
    query: Any,
    params: Parameters,
    state: State,
    out: Any,
    status: WarpStatus,
    workspace: Any,
) -> BoundOperation:
    """Record a standalone mechanical evaluation with fixed storage.

    Args:
        query: Resolved mechanical terms query.
        params: Physical values editable in place.
        state: State storage editable in place.
        out: Destination arrays in model order.
        status: Caller diagnostics retained across launches.
        workspace: Optional scratch belonging to the query.

    Returns:
        Commands owning all storage read during replay.
    """
    run = query.runtime
    if (
        run.device.runtime.tape is not None
        or run.device.is_capturing
        or commands.is_preparing()
    ):
        raise RuntimeError("Bind before capture or tape recording")
    tables = commands.FieldTables(fixed=True)
    with commands.prepare(tables) as calls:
        result, diagnostics = query(
            params, state, out=out, status=status, workspace=workspace, errors="return"
        )
    return BoundOperation(
        run, calls, tables, (params, state), result, status=diagnostics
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
