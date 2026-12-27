"""Replace Warp worlds between episodes and preserve unaffected rows."""

from collections.abc import Mapping
from copy import copy
from dataclasses import replace
from typing import Any

import numpy as np
import warp as wp

from ... import model as sm
from .. import defaults
from ..arrays import Control, Data, Parameters, State
from ..runtime import ModelRuntime
from .capture import Replay
from .fields import bind_fields, describe_fields
from .groups import partition
from .layouts import entities, layout_signature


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


class UpdatePlan:
    """Single-use replacement transaction for an idle Warp runtime."""

    def __init__(
        self, runtime: ModelRuntime, replacements: Mapping[int, sm.Model]
    ) -> None:
        """Validate the new world order and compare layout requirements.

        Args:
            runtime: Runtime at an episode boundary.
            replacements: Global rows mapped to built mechanisms.

        Returns:
            None. Store the prepared metadata without changing live data.
        """
        if not replacements or any(
            type(i) is not int
            or not 0 <= i < runtime.num_worlds
            or not isinstance(m, sm.Model)
            for i, m in replacements.items()
        ):
            raise ValueError("Supply valid world IDs and built replacement models")
        self._old = runtime
        self._changed = tuple(sorted(replacements))
        self._next = ModelRuntime.from_models(
            [replacements.get(i, m) for i, m in enumerate(runtime.models)],
            backend="warp",
            device=runtime.device,
            dtype=runtime.dtype,
            forward_dynamics_solver=runtime.forward_dynamics_solver,
        )
        self._next.query("state_derivative")
        self._next.query("forward_dynamics")
        self._rows = {}
        self._limits = {}
        self._mapping = {}
        self._stats = {
            "retained_fields": 0,
            "reused_workspaces": 0,
            "discarded_workspaces": 0,
            "storage_bytes": 0,
            "staging_bytes": 0,
            "reused_fields": 0,
            "new_fields": 0,
            "capacity_overflows": 0,
            "reused_graphs": 0,
        }
        self._applied = False
        self._compatible = True
        changed = set(self._changed)
        old_groups = {ids: m for m, ids in runtime.groups.items()}
        for model, ids in self._next.groups.items():
            old_ids = runtime.groups.get(model, ())
            indices = {row: i for i, row in enumerate(old_ids)}
            rows = tuple(-1 if row in changed else indices[row] for row in ids)
            if changed.intersection(ids) or ids != old_ids:
                self._rows[model] = rows
                self._limits[model] = min(rows), max(rows)
            previous = old_groups.get(ids)
            if previous is not None and (
                previous is model
                or layout_signature(previous) == layout_signature(model)
            ):
                keys = zip(entities(previous), entities(model), strict=True)
                for a, b in keys:
                    self._mapping[previous, a] = (model, b)
            else:
                self._compatible = False
            mounts = [x.frame for x in model.spec.inertias] + [
                x.parent for x in model.spec.connections
            ]
            for frame in mounts:
                size = np.atleast_1d(frame.coordinate).shape[0]
                if size == 1:
                    continue
                prior = runtime._frame_rows.get(model, tuple(range(len(old_ids))))
                selected = tuple(
                    prior[indices[row]] if row in indices else i
                    for i, row in enumerate(ids)
                )
                if (
                    any(i >= size for i in selected)
                    or len(set(selected)) != len(selected)
                    or (not old_ids and size != len(ids))
                ):
                    raise ValueError(
                        "Supply a new model with matching per-world mount coordinates"
                    )
                self._next._frame_rows[model] = selected

    def explain(self) -> dict[str, Any]:
        """Report affected layouts and measured storage reuse.

        Returns:
            Global changes, changed model groups, structural eligibility for
            replay and counters for the last successful transaction.
        """
        return {
            "worlds": self._changed,
            "affected_groups": tuple(self._next.groups[m] for m in self._rows),
            "rebind": not self._compatible,
            "recapture": not self._compatible,
            "program_hits": getattr(self._next._programs, "hits", 0),
            "program_builds": getattr(self._next._programs, "builds", 0),
            **self._stats,
        }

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
                if key in self._old._capacity:
                    run._capacity[key] = self._old._capacity[key]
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
        if self._compatible and hasattr(old, "_layout_groups"):
            current = {g.runtime._world_ids: g.runtime for g in partition(self._next)}
            for group in old._layout_groups:
                destination = current.get(group.runtime._world_ids)
                if destination is not None:
                    self._transfer_workspaces(group.runtime, destination, stats)
        if hasattr(old._programs, "entries"):
            self._next._programs.entries = old._programs.entries.copy()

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
        stream = wp.get_stream(old.device) if old.device.is_cuda else None
        retained = {}
        for name, (owner, groups) in getattr(old._workspaces, "groups", {}).items():
            selected = {}
            for m, group in groups.items():
                if owner != stream or (m, None) not in self._mapping:
                    stats["discarded_workspaces"] += 1
                    continue
                model = self._mapping[m, None][0]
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
    ) -> tuple[ModelRuntime, Parameters, State, Control]:
        """Commit replacement rows, resetting their clocks and actuator memory.

        Call between episodes after all readers on other streams have finished.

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
        old._check_live()
        if (
            old.device.is_capturing
            or old.device.runtime.tape is not None
            or old._recordings
        ):
            raise RuntimeError(
                "Finish capture and close active recordings before an update"
            )
        for x, cls in ((params, Parameters), (state, State), (control, Control)):
            if not isinstance(x, cls) or x.runtime is not old:
                raise ValueError("Supply operands from the original runtime")
        stats = self._stats.copy()
        copies = []
        new_params = self._stage(params, defaults.parameters, copies, stats)
        new_state = self._stage(state, defaults.state, copies, stats)
        new_control = self._stage(control, defaults.control, copies, stats)
        self._reuse_workspaces(stats)
        stats["storage_bytes"] = sum(
            x.capacity
            for obj in (new_params, new_state, new_control)
            for x in obj._leaves.values()
        )
        stats["staging_bytes"] = sum(x.capacity for _, x in copies) * 2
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
            raise
        self._stats = stats
        self._compatible &= not stats["capacity_overflows"]
        self._applied = True
        self._source = (params, state, control)
        self._destination = (new_params, new_state, new_control)
        old._retired = True
        return self._next, new_params, new_state, new_control

    def rebind(self, replay: Replay) -> Replay:
        """Transfer a compatible graph without recording new CUDA commands.

        Args:
            replay: Step graph using the original parameters and commands.

        Returns:
            A checked replay on the new runtime reusing the CUDA graph.

        Raises:
            ValueError: If grouping, layout, ownership or addresses changed.
        """
        if not self._applied or not self._compatible:
            raise ValueError("This update requires a new graph")
        self._next._check_live()
        params, entry, control = self._source
        for op in replay.operations:
            if op._record is not None or op.inputs[1] is not entry:
                raise ValueError(
                    "The graph must start at the updated entry state and consume consecutive outputs"
                )
            entry = op.out
        mapped = {
            id(x): y for x, y in zip(self._source, self._destination, strict=True)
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
                    self._next,
                    {
                        (*self._mapping[m, e], k): v
                        for (m, e, k), v in x._leaves.items()
                    },
                )
            return mapped[id(x)]

        operations = []
        for op in replay.operations:
            if (
                op.runtime is not self._old
                or op._record is not None
                or op.inputs[0] is not params
                or op.inputs[2] is not control
            ):
                raise ValueError("Expected a step graph with the updated operands")
            new = copy(op)
            new.runtime = self._next
            new._integrator = replace(op._integrator, runtime=self._next)
            new.inputs = (
                mapped[id(params)],
                migrate(op.inputs[1]),
                mapped[id(control)],
            )
            new.out = migrate(op.out)
            if new._signature() != op._addresses:
                raise ValueError("Captured addresses changed")
            operations.append(new)
        self._stats["reused_graphs"] += 1
        return replace(replay, operations=tuple(operations))
