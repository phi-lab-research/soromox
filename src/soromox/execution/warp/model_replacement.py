"""Change model assignments on Warp and preserve unaffected rows."""

from collections.abc import Mapping
from copy import copy
from dataclasses import replace
from functools import partial
from typing import Any
from weakref import ReferenceType, ref

import warp as wp

from ... import model as sm
from .. import defaults
from ..arrays import Control, Data, Parameters, State
from ..model_replacement import ModelReplacementResult, ModelReplacementStats
from ..runtime import ModelRuntime
from .fields import bind_fields, describe_fields
from .groups import LayoutBatch, can_group, execution_batches, partition
from .layouts import entities, layout_signature, varying_mounts
from .scheduling.cuda.graph import CudaGraph
from .scheduling.cuda.streams import current_stream


@wp.kernel
def _move_kernel(
    source: wp.array[Any], dest: wp.array[Any], rows: wp.array[int]
) -> None:
    """Gather surviving rows and leave new rows at their initial values.

    Args:
        source: Original field views.
        dest: Staged replacement buffers.
        rows: Old local index per new row, negative for a replacement.

    Returns:
        None. Each thread writes one field of one retained world.
    """
    i, row = wp.tid()
    old = rows[row]
    if old >= 0:
        x = source[i].values
        y = dest[i].values
        width = source[i].width
        for j in range(width):
            y[row * width + j] = x[(old * width + j) % x.shape[0]]


def replace_models(
    runtime: ModelRuntime,
    replacements: Mapping[int, sm.Model],
    params: Parameters,
    state: State,
    control: Control,
) -> ModelReplacementResult:
    """Stage a batch of replacements and commit only after validation.

    Args:
        runtime: Warp runtime after pending operations have finished.
        replacements: Global IDs and their new models.
        params: Current physical fields.
        state: Accepted state.
        control: Current commands.

    Returns:
        New runtime and operands with measured storage reuse.
    """
    if (
        runtime.device.is_capturing
        or runtime.device.runtime.tape is not None
        or runtime._recordings
    ):
        raise RuntimeError(
            "Finish capture and close active recordings before replacement"
        )
    for operand, cls in ((params, Parameters), (state, State), (control, Control)):
        if not isinstance(operand, cls) or operand.runtime is not runtime:
            raise ValueError("Supply operands from the original runtime")
    return _ModelReplacement(runtime, replacements).apply(params, state, control)


class _ModelReplacement:
    """Single-use replacement transaction for an idle Warp runtime."""

    def __init__(
        self, runtime: ModelRuntime, replacements: Mapping[int, sm.Model]
    ) -> None:
        """Validate model assignments and compare layout requirements.

        Args:
            runtime: Idle Warp runtime.
            replacements: Global rows mapped to built mechanisms.

        Returns:
            None. Store the prepared metadata without changing live data.
        """
        if (
            not isinstance(replacements, Mapping)
            or not replacements
            or any(
                type(i) is not int
                or not 0 <= i < runtime.num_worlds
                or not isinstance(m, sm.Model)
                for i, m in replacements.items()
            )
        ):
            raise ValueError("Supply valid world IDs and built replacement models")
        self._old = runtime
        self._changed = tuple(sorted(replacements))
        self._next = ModelRuntime.from_models(
            [replacements.get(i, m) for i, m in enumerate(runtime.models)],
            backend="warp",
            device=runtime.device,
            dtype=runtime.dtype,
            num_threads=runtime.num_threads,
            forward_dynamics_solver=runtime.forward_dynamics_solver,
            max_concurrent_loads=runtime.max_concurrent_loads,
        )
        self._next._cpu_pool = runtime._cpu_pool
        # Preserve original physical rows even while a model has no active worlds.
        self._next._mount_worlds = runtime._mount_worlds.copy()
        for model, ids in runtime.groups.items():
            if model not in self._next.groups:
                self._select_mounts(model, ids)
        self._next.query("state_derivative")
        self._next.query("forward_dynamics")
        self._rows = {}
        self._limits = {}
        self._mapping = {}
        self._compatible = True
        changed = set(self._changed)
        old_groups = {ids: m for m, ids in runtime.groups.items()}
        for model, ids in self._next.groups.items():
            old_ids = runtime.groups.get(model, ())
            if ids != old_ids or not changed.isdisjoint(ids):
                indices = {row: i for i, row in enumerate(old_ids)}
                rows = tuple(-1 if row in changed else indices[row] for row in ids)
                self._rows[model] = rows
                self._limits[model] = min(rows), max(rows)
            self._select_mounts(model, ids)
            previous = old_groups.get(ids)
            if (
                previous is not None
                and runtime._frame_rows.get(previous)
                == self._next._frame_rows.get(model)
                and (
                    previous is model
                    or layout_signature(previous) == layout_signature(model)
                )
            ):
                keys = zip(entities(previous), entities(model), strict=True)
                for a, b in keys:
                    self._mapping[previous, a] = (model, b)
            else:
                self._compatible = False

    def _select_mounts(self, model: sm.Model, ids: tuple[int, ...]) -> None:
        """Resolve physical mount coordinates by their original global world IDs.

        Args:
            model: Model entering, leaving or remaining in the batch.
            ids: Current global world IDs in local order.

        Returns:
            None. Preserve the original order while the build is reachable.
        """
        for frame in varying_mounts(model):
            original = self._next._mount_worlds.setdefault(
                model, self._old.groups.get(model, ids)
            )
            rows = {world: i for i, world in enumerate(original)}
            if len(frame.coordinate) != len(original) or not rows.keys() >= set(ids):
                raise ValueError(
                    "Supply a new model with matching per-world mount coordinates"
                )
            if ids != original and model in self._next.groups:
                self._next._frame_rows[model] = tuple(rows[world] for world in ids)

    def _stage(
        self, data: Data, create: Any, copies: list, stats: dict[str, int]
    ) -> Data:
        """Stage only changed groups and defer all writes to live buffers.

        Args:
            data: Current parameters, state or controls.
            create: Default constructor for a subset of model groups.
            copies: Deferred copies with stable destinations.
            stats: Transaction counters.

        Returns:
            Operand tree with retained storage and new group layouts.
        """
        run = self._next
        leaves = {}
        previous = {}
        for key, x in data._leaves.items():
            model, entity, name = key
            if model in run.groups and model not in self._rows:
                leaves[key] = x
                stats["retained_fields"] += 1
                capacity = self._old._capacity.get(key)
                if capacity is not None and capacity.ptr == x.ptr:
                    run._capacity[key] = capacity
            elif (model, entity) in self._mapping:
                previous[(*self._mapping[model, entity], name)] = (key, x)
            elif model in run.groups:
                previous[key] = (key, x)
        fresh = create(run, models=tuple(self._rows))
        moves = {m: [] for m in self._rows}
        for key, dest in fresh._leaves.items():
            model = key[0]
            rows = self._rows[model]
            count = len(rows)
            first, last = self._limits[model]
            if key not in previous:
                leaves[key] = dest
                stats["new_fields"] += 1
                stats["allocated_bytes"] += dest.capacity
                continue
            old_key, source = previous[key]
            if source.shape[1:] != dest.shape[1:]:
                raise ValueError("Incompatible field layout")
            if source.shape[0] == 1 and first >= 0 and not isinstance(data, State):
                leaves[key] = source
                stats["retained_fields"] += 1
                continue
            if source.shape[0] > 1 or last >= 0:
                dest = run._ops.broadcast(dest, count)
            if last >= 0 and source.size:
                moves[model].append((source, dest))
            capacity = self._old._capacity.get(old_key, source)
            if capacity.ptr != source.ptr:
                capacity = source
            if capacity.shape[0] >= dest.shape[0] and dest.size:
                view = (
                    capacity
                    if capacity.shape == dest.shape
                    else capacity[: dest.shape[0]]
                )
                copies.append((view, dest))
                leaves[key] = view
                if capacity.shape != dest.shape:
                    run._capacity[key] = capacity
                stats["reused_fields"] += 1
            elif dest.size:
                leaves[key] = dest
                stats["new_fields"] += 1
                stats["allocated_bytes"] += dest.capacity
                stats["capacity_overflows"] += 1
            else:
                leaves[key] = dest
                if source.shape == dest.shape:
                    leaves[key] = source
        for model, pairs in moves.items():
            if pairs:
                src, dst = zip(*pairs, strict=True)
                rows = self._rows[model]
                wp.launch(
                    _move_kernel,
                    (len(pairs), len(rows)),
                    inputs=[
                        describe_fields(run, src),
                        describe_fields(run, dst),
                        wp.array(rows, dtype=int, device=run.device),
                    ],
                    device=run.device,
                )
        order = {m: i for i, m in enumerate(run.groups)}
        ordered = {
            key: leaves[key] for key in sorted(leaves, key=lambda k: order[k[0]])
        }
        return type(data)(run, ordered)

    def _reuse_workspaces(self, stats: dict[str, int]) -> None:
        """Transfer compatible per-model scratch on the current thread.

        Args:
            stats: Counts of retained and evicted group workspaces.

        Returns:
            None. Mark compatible groups for the next query on this stream.
        """
        old = self._old
        self._transfer_workspaces(old, self._next, stats)
        if hasattr(old, "_layout_groups"):
            current = {g.runtime._world_ids: g.runtime for g in partition(self._next)}
            for group in old._layout_groups:
                destination = current.get(group.runtime._world_ids)
                source = group.runtime.models[0]
                if destination is not None and self._mapping.get((source, None)) == (
                    destination.models[0],
                    None,
                ):
                    self._transfer_workspaces(group.runtime, destination, stats)
                else:
                    cached = getattr(group.runtime._workspaces, "groups", {})
                    stats["discarded_workspaces"] += sum(
                        len(groups) for _, groups in cached.values()
                    )
        batch = getattr(old._workspaces, "cuda_layout_batch", None)
        if batch is not None:
            # The combined CUDA schedule owns a separate set of per-layout
            # workspaces. Rebuild its launch table and keep unchanged rows.
            batches = execution_batches(self._next) if can_group(self._next) else []
            if batches and isinstance(batches[0], LayoutBatch):
                self._transfer_workspaces(batch.runtime, batches[0].runtime, stats)
            else:
                cached = getattr(batch.runtime._workspaces, "groups", {})
                stats["discarded_workspaces"] += sum(
                    len(groups) for _, groups in cached.values()
                )
        self._next._derivative_cache.entries = old._derivative_cache.entries.copy()

    def _transfer_workspaces(
        self, old: ModelRuntime, new: ModelRuntime, stats: dict[str, int]
    ) -> None:
        """Remap device fields to the corresponding execution layout.

        Args:
            old: Original batch or packed subgroup.
            new: New runtime with the same world order.
            stats: Counters for this update.

        Returns:
            None. The destination owns the transferred workspace.
        """
        stream = current_stream(old.device)
        retained = {}
        for name, (owner, groups) in getattr(old._workspaces, "groups", {}).items():
            selected = {}
            for m, group in groups.items():
                if owner != stream or (m, None) not in self._mapping:
                    stats["discarded_workspaces"] += 1
                    continue
                model = self._mapping[m, None][0]
                if old.groups[m] != new.groups.get(model):
                    stats["discarded_workspaces"] += 1
                    continue
                keys = tuple(
                    (*self._mapping[m, entity], field)
                    for _, entity, field in group.layout.fields
                )
                layout = replace(group.layout, model=model, fields=keys)
                selected[model] = replace(
                    group, layout=layout, bind_params=bind_fields(new, keys)
                )
                stats["reused_workspaces"] += 1
            if selected:
                retained[name] = (stream, selected)
        new._workspaces.groups = retained

    def apply(
        self, params: Parameters, state: State, control: Control
    ) -> ModelReplacementResult:
        """Commit replacement rows, resetting their clocks and actuator memory.

        Wait for all readers on other streams to finish before calling.

        Args:
            params: Current physical fields.
            state: Accepted state.
            control: Current command buffers.

        Returns:
            New runtime and operands in the original global world order.

        Raises:
            RuntimeError: If the runtime is retired, recording or capturing.
            ValueError: For foreign inputs or incompatible storage.
        """
        old = self._old
        stats = dict.fromkeys(
            (
                "retained_fields",
                "reused_workspaces",
                "discarded_workspaces",
                "reused_fields",
                "new_fields",
                "capacity_overflows",
                "allocated_bytes",
            ),
            0,
        )
        copies = []
        new_params = self._stage(params, defaults.parameters, copies, stats)
        new_state = self._stage(state, defaults.state, copies, stats)
        new_control = self._stage(control, defaults.control, copies, stats)
        self._reuse_workspaces(stats)
        stats["storage_bytes"] = sum(
            self._next._capacity.get(key, x).capacity
            for obj in (new_params, new_state, new_control)
            for key, x in obj._leaves.items()
        )
        stats["staging_bytes"] = sum(x.capacity for _, x in copies) * 2
        rebind = None
        if old.device.is_cuda and self._compatible and not stats["capacity_overflows"]:
            rebind = partial(
                _rebind_cuda_graph,
                source=(ref(params), ref(state), ref(control)),
                destination=(new_params, new_state, new_control),
                mapping=self._mapping,
            )
        result = ModelReplacementResult(
            self._next,
            new_params,
            new_state,
            new_control,
            ModelReplacementStats(
                changed_worlds=self._changed,
                affected_groups=tuple(self._next.groups[m] for m in self._rows),
                **stats,
            ),
            _rebind=rebind,
        )
        # Validate all destinations and finish staging before touching old storage.
        if old.device.is_cuda:
            wp.synchronize_stream(wp.get_stream(old.device))
        backups = [wp.clone(dest) for dest, _ in copies]
        try:
            for dest, source in copies:
                wp.copy(dest, source)
            if old.device.is_cuda:
                wp.synchronize_stream(wp.get_stream(old.device))
        except Exception:
            for (dest, _), backup in zip(copies, backups, strict=True):
                wp.copy(dest, backup)
            if old.device.is_cuda:
                wp.synchronize_stream(wp.get_stream(old.device))
            raise
        old._retired = True
        return result


def _rebind_cuda_graph(
    graph: CudaGraph,
    *,
    source: tuple[
        ReferenceType[Parameters], ReferenceType[State], ReferenceType[Control]
    ],
    destination: tuple[Parameters, State, Control],
    mapping: dict[tuple, tuple],
) -> CudaGraph:
    """Validate every operation before transferring a captured step chain.

    Args:
        graph: Original CUDA graph with its bound operations.
        source: Original operand identities without retaining retired buffers.
        destination: Returned parameters, state and control.
        mapping: Original field owners mapped to replacement owners.

    Returns:
        Checked bindings sharing the captured CUDA commands.

    Raises:
        ValueError: If operands, entry state or step order differ.
        RuntimeError: If storage or the current stream differs from capture.
    """
    if not isinstance(graph, CudaGraph) or not graph.operations:
        raise ValueError("Expected a captured CUDA step graph")
    params, state, control = (item() for item in source)
    if params is None or state is None or control is None:
        raise ValueError("Expected a step graph with the original operands")
    runtime = destination[0].runtime
    entry = state
    for op in graph.operations:
        if op._record is not None or op.inputs[1] is not entry:
            raise ValueError(
                "The graph must start at the updated entry state and consume consecutive outputs"
            )
        entry = op.out
    mapped = {
        id(x): y for x, y in zip((params, state, control), destination, strict=True)
    }

    def migrate(x: State) -> State:
        """Wrap scratch state fields under the new model handles.

        Args:
            x: An original state or step destination.

        Returns:
            State with the same addresses and remapped owners.
        """
        if id(x) not in mapped:
            mapped[id(x)] = State(
                runtime,
                {(*mapping[m, e], k): v for (m, e, k), v in x._leaves.items()},
            )
        return mapped[id(x)]

    rebound = {}
    for op in dict.fromkeys(graph.operations):
        if (
            op.runtime is not params.runtime
            or op._record is not None
            or op.inputs[0] is not params
            or op.inputs[2] is not control
        ):
            raise ValueError("Expected a step graph with the updated operands")
        new = copy(op)
        new.runtime = runtime
        new._integrator = replace(op._integrator, runtime=runtime)
        new.inputs = (
            mapped[id(params)],
            migrate(op.inputs[1]),
            mapped[id(control)],
        )
        new.out = migrate(op.out)
        new._remap_input_owners(mapping)
        new._validate()
        rebound[op] = new
    return replace(graph, operations=tuple(rebound[op] for op in graph.operations))
