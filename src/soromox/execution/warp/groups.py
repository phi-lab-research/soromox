"""Pack worlds by execution layout and restore results for each original model."""

from collections import defaultdict
from dataclasses import dataclass, field, fields, replace
from typing import Any

import numpy as np
import warp as wp

from ...model import Model
from ..actuation.queries import StateDerivative
from ..arrays import Data, State
from ..mechanics.types import DynamicsTerms
from ..runtime import ModelRuntime
from .fields import describe_fields
from .layouts import entities, layout_signature, varying_mounts
from .scheduling import commands as submit
from .scheduling.cuda.streams import current_stream
from .scheduling.queries import retain_for_capture
from .status import WarpStatus


@wp.kernel
def _transfer_kernel(
    local: wp.array[Any], packed: wp.array[Any], ranges: wp.array2d[int], reverse: bool
) -> None:
    """Pack model rows or transpose the broadcast into original storage.

    Args:
        local: Original field buffers, possibly shared across worlds.
        packed: Full row buffers for one execution layout.
        ranges: First packed row and occurrence count for each field.
        reverse: Sum the rows corresponding to each original broadcast input.

    Returns:
        None. Each thread owns its destination row.
    """
    field, row = wp.tid()
    start = ranges[field, 0]
    count = ranges[field, 1]
    width = local[field].width
    if row >= count or width == 0:
        return
    x = local[field].values
    y = packed[field].values
    shared = x.shape[0] == width
    for j in range(width):
        offset = (start + row) * width + j
        if not reverse:
            y[offset] = x[(row * width) % x.shape[0] + j]
        elif shared:
            if row == 0:
                total = wp.float64(0.0)
                for i in range(count):
                    total += wp.float64(y[offset + i * width])
                x[j] = type(x[0])(total)
        else:
            x[row * width + j] = y[offset]


@dataclass
class LayoutGroup:
    """Worlds that share a Warp execution layout and a local runtime.

    Args:
        runtime: Runtime that executes all packed rows using the first model.
        spans: First row and count for each original model.
        owners: Mapping from each original model and entity to its owner in the first model.
    """

    runtime: ModelRuntime
    spans: dict[Model, tuple[int, int]]
    owners: dict[tuple, Any]

    def pack(
        self,
        data: Data,
        *,
        reverse: Data | None = None,
        reuse: bool = False,
        write_back: bool = False,
    ) -> Data:
        """Join fields or distribute their gradients with one device launch.

        Args:
            data: Original inputs supplying field shapes.
            reverse: Packed cotangents for a transpose transfer.
            reuse: Reuse packed storage for the same input on the same stream.
                Captured graphs retain their transfers even after cache eviction.
            write_back: Scatter a packed step into the caller's full state buffers.

        Returns:
            Local operands or gradients in the caller's storage.
        """
        if write_back and (
            not isinstance(data, State) or reverse is None or len(self.spans) == 1
        ):
            raise ValueError("Scatter requires a packed state and multiple models")
        model = self.runtime.models[0]
        if reuse and len(self.spans) > 1:
            scratch = self.runtime._workspaces
            if not hasattr(scratch, "transfers"):
                scratch.transfers = {}
            device = self.runtime.device
            stream = current_stream(device)
            cached = scratch.transfers.get(type(data))
            if cached is not None and cached[0] is data and cached[1] == stream:
                _, _, packed, dim, inputs = cached
                if device.is_capturing:
                    retain_for_capture(device, cached)
                submit.launch(_transfer_kernel, dim, inputs=inputs, device=device)
                return packed
        leaves = {}
        pairs = []
        for key, source in data._leaves.items():
            owner, entity, name = key
            if owner not in self.spans:
                continue
            data._validate_leaf(source, name)
            if source.shape[0] not in (1, self.spans[owner][1]):
                raise ValueError("Incorrect local world count")
            local = model, self.owners[owner, entity], name
            if len(self.spans) == 1:
                if reverse is None:
                    leaves[local] = source
                else:
                    leaves[key] = reverse._leaves[local]
                continue
            if reverse is None:
                if local not in leaves:
                    leaves[local] = wp.empty(
                        (self.runtime.num_worlds, *source.shape[1:]),
                        dtype=source.dtype,
                        device=source.device,
                    )
                target = leaves[local]
            else:
                target = reverse._leaves[local]
                if write_back:
                    if source.shape[0] != self.spans[owner][1]:
                        raise ValueError("Step output needs one row per world")
                    leaves[key] = source
                else:
                    source = leaves[key] = wp.empty(
                        (source.shape[0], *target.shape[1:]),
                        dtype=target.dtype,
                        device=target.device,
                    )
            if (
                source.shape[1:] != target.shape[1:]
                or target.shape[0] != self.runtime.num_worlds
            ):
                raise ValueError("Packed field shape mismatch")
            if source.size:
                pairs.append((source, target, self.spans[owner]))
        result = type(data)(
            data.runtime if reverse is not None else self.runtime, leaves
        )
        if pairs:
            sources, targets, ranges = zip(*pairs, strict=True)
            device = self.runtime.device
            submit.retain(pairs)
            dim = (len(pairs), max(n for _, n in ranges))
            ranges = np.asarray(ranges, dtype=np.int32)
            inputs = [
                describe_fields(self.runtime, sources, dtype=sources[0].dtype),
                describe_fields(self.runtime, targets, dtype=targets[0].dtype),
                wp.array(ranges, dtype=int, device=device),
                reverse is not None,
            ]
            if device.is_capturing:
                # A graph can allocate these arrays on its first replay.
                # Keep them out of the eager cache and retain the upload source.
                retain_for_capture(device, pairs, inputs, ranges)
            elif reuse:
                scratch.transfers[type(data)] = data, stream, result, dim, inputs
            submit.launch(_transfer_kernel, dim, inputs=inputs, device=device)
        return result


def partition(
    run: ModelRuntime,
    selections: dict[Model, tuple] | None = None,
    *,
    separate: bool = False,
) -> list[LayoutGroup]:
    """Group compatible models in local occurrence order.

    Args:
        run: Original ordered worlds.
        selections: Optional indices for selected parameter fields.
        separate: Preserve model-specific frame or load selections.

    Returns:
        Homogeneous groups with reversible owner and row maps.
    """
    if selections is None and not separate and hasattr(run, "_layout_groups"):
        return run._layout_groups
    layouts = defaultdict(list)
    for model in run.groups:
        key = (
            model
            if separate or varying_mounts(model)
            else (layout_signature(model), selections[model] if selections else ())
        )
        layouts[key].append(model)
    batches = []
    for models in layouts.values():
        first = models[0]
        spans = {}
        total = 0
        for model in models:
            count = len(run.groups[model])
            spans[model] = total, count
            total += count
        local = first.prepare(
            backend="warp",
            device=run.device,
            dtype=run.dtype,
            num_worlds=total,
            num_threads=run.num_threads,
            forward_dynamics_solver=run.forward_dynamics_solver,
            max_concurrent_loads=run.max_concurrent_loads,
        )
        local._cpu_pool = run._cpu_pool
        local._derivative_cache = run._derivative_cache
        local._frame_rows = run._frame_rows.copy()
        local._world_ids = tuple(row for model in models for row in run.groups[model])
        owners = {
            (m, x): y
            for m in models
            for x, y in zip(entities(m), entities(first), strict=True)
        }
        batches.append(LayoutGroup(local, spans, owners))
    if selections is None and not separate:
        run._layout_groups = batches
    return batches


@dataclass
class LayoutBatch:
    """Execute several packed layouts together on CUDA.

    Args:
        runtime: One representative model per layout, with all its rows.
        layouts: Original owners and row ranges for each representative.
    """

    runtime: ModelRuntime
    layouts: list[LayoutGroup]
    _bindings: dict[type, Data] = field(default_factory=dict, init=False)

    def pack(self, data: Data, *, reuse: bool = False) -> Data:
        """Bind each representative to its packed fields.

        Args:
            data: Fields in caller order.
            reuse: Refresh existing transfers on the current stream.

        Returns:
            Fields for the combined CUDA launches.
        """
        leaves = {}
        for layout in self.layouts:
            leaves.update(layout.pack(data, reuse=reuse)._leaves)
        # Preserve the descriptor binding across CUDA capture. Each transfer
        # above must still run to pick up in-place edits of the source fields.
        if reuse:
            bound = self._bindings.get(type(data))
            if (
                bound is not None
                and bound._leaves.keys() == leaves.keys()
                and all(bound._leaves[key] is value for key, value in leaves.items())
            ):
                return bound
        result = type(data)(self.runtime, leaves)
        if reuse:
            self._bindings[type(data)] = result
        return result


def execution_batches(run: ModelRuntime) -> list[LayoutGroup | LayoutBatch]:
    """Keep compatible CUDA stages together after merging duplicate layouts.

    Args:
        run: Original ordered worlds.

    Returns:
        One batch for mixed unconstrained CUDA layouts, otherwise one per layout.
    """
    layouts = partition(run)
    if not run.device.is_cuda or run.has_constraints or len(layouts) == 1:
        return list(layouts)
    scratch = run._workspaces
    if not hasattr(scratch, "cuda_layout_batch"):
        local = ModelRuntime.from_models(
            [model for layout in layouts for model in layout.runtime.models],
            backend="warp",
            device=run.device,
            dtype=run.dtype,
            forward_dynamics_solver=run.forward_dynamics_solver,
            max_concurrent_loads=run.max_concurrent_loads,
        )
        local._world_ids = tuple(
            row for layout in layouts for row in layout.runtime._world_ids
        )
        local._frame_rows = run._frame_rows.copy()
        scratch.cuda_layout_batch = LayoutBatch(local, layouts)
    return [scratch.cuda_layout_batch]


def split(group: LayoutGroup | LayoutBatch, result: Any) -> dict[Model, Any]:
    """Expose contiguous model views of a packed query result.

    Args:
        group: Execution layout and model spans.
        result: Local state, dynamics terms, rates or array.

    Returns:
        Values keyed by original model.
    """
    parts = {}
    if isinstance(group, LayoutBatch):
        for layout in group.layouts:
            owner = layout.runtime.models[0]
            if isinstance(result, State):
                part = State(
                    layout.runtime,
                    {key: x for key, x in result._leaves.items() if key[0] is owner},
                )
            else:
                part = result[owner]
            parts.update(split(layout, part))
        return parts
    if len(group.spans) == 1 and not isinstance(result, State):
        return {group.runtime.models[0]: result}
    for model, (start, count) in group.spans.items():
        rows = slice(start, start + count)
        if isinstance(result, State):
            parts[model] = {
                (model, e, k): x[rows]
                if x.size
                else wp.empty((count, *x.shape[1:]), dtype=x.dtype, device=x.device)
                for (_, e, k), x in result._leaves.items()
            }
        else:

            def view(x: wp.array, rows: slice = rows, count: int = count) -> wp.array:
                """Select possibly empty rows.

                Args:
                    x: Local result.
                    rows: Row slice.
                    count: Local world count.

                Returns:
                    A model view with the same trailing dimensions.
                """
                return (
                    x[rows]
                    if x.size
                    else wp.empty((count, *x.shape[1:]), dtype=x.dtype, device=x.device)
                )

            if isinstance(result, tuple):
                parts[model] = type(result)(*(view(x) for x in result))
            elif isinstance(result, DynamicsTerms):
                parts[model] = DynamicsTerms(
                    *(view(getattr(result, f.name)) for f in fields(result))
                )
            else:
                parts[model] = view(result)
    return parts


def combine(run: ModelRuntime, parts: dict[Model, Any]) -> Any:
    """Restore the same structure as the heterogeneous primal query.

    Args:
        run: Caller runtime.
        parts: Per-model outputs in local occurrence order.

    Returns:
        A state, rates with model fields or a model dictionary.
    """
    first = parts[run.models[0]]
    if isinstance(first, dict):
        return State(
            run, {k: x for model in run.groups for k, x in parts[model].items()}
        )
    if isinstance(first, StateDerivative):
        return StateDerivative(
            *({m: parts[m][i] for m in run.groups} for i in range(3))
        )
    return {m: parts[m] for m in run.groups}


@wp.kernel
def _transfer_status_kernel(
    ids: wp.array[int],
    code: wp.array[int],
    operation: wp.array[int],
    field: wp.array[int],
    step: wp.array[int],
    time: wp.array[wp.float64],
    gather: bool,
    codes: wp.array[int],
    operations: wp.array[int],
    fields: wp.array[int],
    steps: wp.array[int],
    times: wp.array[wp.float64],
) -> None:
    """Restore each result to its original world.

    Args:
        ids: Global rows.
        code: Local failure codes.
        operation: Local operation identifiers.
        field: Local field identifiers.
        step: Local failure steps.
        time: Local failure times.
        gather: Read global rows into local storage before a bound step.
        codes: Global failure codes.
        operations: Global operation identifiers.
        fields: Global field identifiers.
        steps: Global failure steps.
        times: Global failure times.

    Returns:
        None. Writes the five diagnostic fields.
    """
    i = wp.tid()
    j = ids[i]
    if gather:
        code[i] = codes[j]
        operation[i] = operations[j]
        field[i] = fields[j]
        step[i] = steps[j]
        time[i] = times[j]
        return
    codes[j] = code[i]
    operations[j] = operation[i]
    fields[j] = field[i]
    steps[j] = step[i]
    times[j] = time[i]


def can_group(run: ModelRuntime) -> bool:
    """Check whether packing eliminates duplicate execution.

    Args:
        run: Caller runtime.

    Returns:
        Whether distinct model identities share a layout.
    """
    # Constrained steps also need local tangent layouts and frame owners.
    return len(run.groups) > 1 and (
        run.has_constraints or len(partition(run)) < len(run.groups)
    )


def execute(
    run: ModelRuntime, operation: Any, *inputs: Data | dict | None, **options: Any
) -> tuple[Any, WarpStatus]:
    """Run one eager step, projection or mechanical query per layout.

    Args:
        run: Original world batch.
        operation: Integrator or query name.
        *inputs: Model fields or generalized loads in caller storage.
        **options: Projection options.

    Returns:
        Per-model values and diagnostics in global world order.
    """
    status = run.status()
    parts = {}
    batches = (
        partition(run) if operation == "actuation_matrix" else execution_batches(run)
    )
    for group in batches:
        local = group.runtime
        args = []
        for x in inputs:
            if isinstance(x, Data):
                if x.runtime is not run:
                    raise ValueError("Expected operands from this runtime")
                args.append(group.pack(x, reuse=True))
            elif isinstance(x, dict):
                data = Data(run, {(m, None, "input"): a for m, a in x.items()})
                packed = group.pack(data)._leaves
                args.append(
                    {m: packed[m, None, "input"] for m in local.groups}
                    if isinstance(group, LayoutBatch)
                    else packed[local.models[0], None, "input"]
                )
            elif x is None:
                args.append(None)
            else:
                raise TypeError("Expected heterogeneous model operands")
        if not isinstance(operation, str):
            if not hasattr(operation._scratch, "group_integrators"):
                operation._scratch.group_integrators = {}
            integrators = operation._scratch.group_integrators
            if local not in integrators:
                integrators[local] = replace(operation, runtime=local)
            result, diagnostics = integrators[local]._advance(*args)
        elif operation == "actuation_matrix":
            terms, diagnostics = local.query(operation).evaluate(*args, **options)
            result = terms[local.models[0]]
        else:
            result, diagnostics = local.query(operation).evaluate(
                *args[:2], generalized_input=args[2]
            )
        parts.update(split(group, result))
        transfer_status(diagnostics, status, gather=False)
    return combine(run, parts), status


def transfer_status(local: WarpStatus, status: WarpStatus, *, gather: bool) -> None:
    """Move sticky diagnostics between packed and global world order.

    Args:
        local: Diagnostics with the original global world IDs.
        status: Caller storage in global order.
        gather: Read global rows before the step or scatter local results after it.

    Returns:
        None. Submit one transfer for this layout.
    """
    submit.launch(
        _transfer_status_kernel,
        local.code.size,
        inputs=[
            local.world_id,
            local.code,
            local.operation,
            local.field,
            local.step,
            local.time,
            gather,
        ],
        outputs=[status.code, status.operation, status.field, status.step, status.time],
        device=status.code.device,
    )
