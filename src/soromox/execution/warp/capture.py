"""Prepare fixed Warp commands before optional CUDA graph capture."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import warp as wp

from ..arrays import Control, Data, Parameters, State
from ..derivatives import InputCotangents, Linearization
from ..integration.fixed import FixedStepIntegrator
from ..runtime import ModelRuntime
from . import commands
from .integration.fixed import allocate_step_storage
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
        return tuple(
            (x.ptr, x.shape, x.strides, x.dtype, x.device)
            for x in _arrays((self.inputs, self.out, self.status))
        )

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
        output = self.launch()
        if self.status is not None:
            self.status.raise_if_failed()
        self._warm = True
        return output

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
        return self._capture((self, *following), continue_in_place=False)

    def _capture(
        self, operations: tuple["BoundOperation", ...], *, continue_in_place: bool
    ) -> "CudaGraph":
        """Check dependencies and record the sequence.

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
                if (current._integrator.dt, current._integrator.operator) != (
                    self._integrator.dt,
                    self._integrator.operator,
                ):
                    raise ValueError("Use the same integration method and dt")
        for op in operations:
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
                op.launch()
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
) -> BoundOperation:
    """Prepare one integration step on the current Warp stream.

    Args:
        owner: Fixed integration method and duration.
        params: Device parameter fields.
        state: Current state.
        control: Constant commands or zero.
        out: Independent state storage.
        status: Caller-owned sticky diagnostics.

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
    scratch = allocate_step_storage(owner, state, status, wp.empty_like(status.code))
    tables = commands.FieldTables()
    with commands.prepare(tables) as calls:
        commands.retain(scratch)
        owner._advance(params, state, control, status, out, scratch=scratch)
        for model, ids in scratch.world_ids.items():
            commands.launch(
                _stamp_kernel,
                ids.size,
                inputs=[
                    ids,
                    state[model].time,
                    status.code,
                    status.step,
                    status.time,
                    status._counts,
                ],
                device=run.device,
            )
    return BoundOperation(
        run,
        calls,
        tables,
        (params, state, control),
        out,
        status=status,
        integrator=owner,
    )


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


def capture_steps(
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
    scratch = owner.runtime.allocate_state()
    forward = bind(owner, params, state, control, out=scratch, status=status)
    pair = [forward]
    if steps > 1:
        pair.append(bind(owner, params, scratch, control, out=state, status=status))
    saved = {
        key: wp.clone(x) for key, x in state._leaves.items() if x.size and steps > 1
    }
    try:
        for operation in pair:
            operation.warmup()
    finally:
        for key, x in saved.items():
            wp.copy(state._leaves[key], x)
        status.clear()
    return forward._capture(
        tuple(pair[i % 2] for i in range(steps)), continue_in_place=True
    )
