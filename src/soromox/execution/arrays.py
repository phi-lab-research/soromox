"""Backend-neutral ownership, selectors and functional data updates."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Self, TypeVar

import numpy as np

from .. import model as sm

if TYPE_CHECKING:
    from .runtime import ModelRuntime


def import_tree(
    runtime: ModelRuntime, tree: Any, copy: bool, path: str = "input"
) -> Any:
    """Import array leaves at an explicit ownership boundary.

    Args:
        runtime: Receiving runtime.
        tree: Array or nested list, tuple and dictionary of arrays.
        copy: Allocate independent storage when true.
        path: Parent path for validation diagnostics.

    Returns:
        Imported tree preserving the original structure.
    """
    if isinstance(tree, dict):
        return {
            k: import_tree(runtime, v, copy, f"{path}[{k!r}]") for k, v in tree.items()
        }
    if isinstance(tree, (list, tuple)):
        return type(tree)(
            import_tree(runtime, v, copy, f"{path}[{i}]") for i, v in enumerate(tree)
        )
    try:
        return runtime._ops.import_array(runtime, tree, copy)
    except (TypeError, ValueError, RuntimeError, BufferError) as error:
        raise ValueError(f"{path}: {error}") from error


class Data:
    """Store independent numeric leaves keyed by build, entity and field."""

    def __init__(self, runtime: ModelRuntime, leaves: dict) -> None:
        """Bind native fields to their world and model metadata.

        Args:
            runtime: Owner of the field layout.
            leaves: Device arrays indexed by model, entity and field.
        """
        self.runtime = runtime
        self._leaves = leaves

    def _validate_leaf(self, value: Any, name: str) -> None:
        """Check native storage against the owning runtime.

        Args:
            value: One native field.
            name: Field name for diagnostics.
        """
        self.runtime._ops.validate(self.runtime, value, name)

    def tangent(
        self,
        fields: Mapping[sm.ParameterRef, Any] | None = None,
        *,
        coordinates: str = "storage",
        **directions: Any,
    ) -> Self:
        """Construct a direction for the selected state coordinates.

        Args:
            fields: Directions keyed by parameter references.
            coordinates: Use "storage" for the original fields or "tangent"
                for a state direction with one configuration entry per velocity.
            **directions: State fields or actuator names mapped to native arrays
                with the selected shape, source dtype, device and row count.

        Returns:
            New container referencing the supplied directions and zero arrays
            for every omitted field.

        Raises:
            TypeError: If the array backend or dtype differs from the runtime.
            ValueError: If a field, shape or device differs from the source.
        """
        if coordinates == "tangent" and isinstance(self, State):
            leaves = self._leaves.copy()
            for model in self.runtime.groups:
                leaves[model, None, "q"] = leaves[model, None, "v"]
            return _tangent(
                State(self.runtime, leaves), dict(fields or {}) | directions
            )
        if coordinates != "storage":
            raise ValueError("Use storage coordinates or tangent for State")
        return _tangent(self, dict(fields or {}) | directions)

    def __getitem__(self, key: Any) -> Selection:
        """Select a model, entity or path.

        Args:
            key: Model, handle, tuple or inclusive slice.

        Returns:
            A view of the selected operands.
        """
        return Selection(self)[key]

    def __getattr__(self, name: str) -> Any:
        """Read a physical field by its public name.

        Args:
            name: Field name.

        Returns:
            Native array or selected column metadata.
        """
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(Selection(self), name)

    @property
    def at(self) -> Selection:
        """Start a functional edit.

        Returns:
            Selector whose set method returns a new complete container.
        """
        return Selection(self)

    def worlds(self, ids: Sequence[int]) -> Selection:
        """Gather global rows in the supplied order.

        Args:
            ids: Distinct global world IDs for one build.

        Returns:
            A selection retaining the world axis.
        """
        return Selection(self).worlds(ids)

    def world(self, index: int) -> Selection:
        """Select one global row.

        Args:
            index: Global world ID.

        Returns:
            A selection with a singleton leading axis.
        """
        return self.worlds((index,))


class Parameters(Data):
    """Physical inputs, stored separately for each editable entity field."""


class State(Data):
    """Independent configuration, velocity and actuator memory per world."""


class Control(Data):
    """Commands with one source row count per actuator."""


@dataclass(frozen=True)
class Selection:
    """Resolve the same world and column maps for reads and writes."""

    data: Data
    model: sm.Model | None = None
    key: Any = None
    ids: tuple[int, ...] | None = None

    def __getitem__(self, key: Any) -> Selection:
        """Narrow this selection to one model or entity set.

        Args:
            key: Build, handle or ordered selection.

        Returns:
            A view using the selected rows and columns.
        """
        run = self.data.runtime
        if isinstance(key, sm.Model):
            if (
                key not in run.groups
                or self.model not in (None, key)
                or self.key is not None
            ):
                raise ValueError("Unknown or conflicting model selection")
            return replace(self, model=key)
        if self.key is not None:
            raise ValueError("Entity already selected")
        candidates = [self.model] if self.model else list(run.groups)
        if len(candidates) > 1:
            matches = []
            for candidate in candidates:
                try:
                    candidate[key]
                except (ValueError, TypeError):
                    continue
                matches.append(candidate)
            if len(matches) != 1:
                raise ValueError("Ambiguous or foreign handle. Select its model first")
            candidates = matches
        model = candidates[0]
        if isinstance(self.data, Parameters):
            selected = model.parameters[key]
        else:
            selected = model[key]
            if not isinstance(selected, (sm.CoordinateSelection, sm.ActuatorSelection)):
                selected = model[selected,]
        return replace(self, model=model, key=selected)

    def worlds(self, ids: Sequence[int]) -> Selection:
        """Choose global rows within one model.

        Args:
            ids: Ordered world IDs.

        Returns:
            A selection scoped to the requested rows.
        """
        ids = tuple(ids)
        models = self.data.runtime.models
        if (
            not ids
            or len(set(ids)) != len(ids)
            or any(type(i) is not int or not 0 <= i < len(models) for i in ids)
        ):
            raise ValueError("Expected distinct valid world IDs")
        model = self.model or models[ids[0]]
        if any(
            models[i] is not model or self.ids is not None and i not in self.ids
            for i in ids
        ):
            raise ValueError("World IDs must belong to the selected model")
        return replace(self, model=model, ids=ids)

    def _owner(self) -> sm.Model:
        self.data.runtime._check_live()
        if self.model is not None:
            return self.model
        if len(self.data.runtime.groups) > 1:
            raise ValueError("Select a model for heterogeneous data")
        return self.data.runtime.models[0]

    @property
    def world_ids(self) -> tuple[int, ...]:
        """Identify rows in caller order.

        Returns:
            Global world IDs for this selection.
        """
        return self.ids or self.data.runtime.groups[self._owner()]

    def _fields(self, name: str) -> tuple[list, tuple | None, str]:
        """Map a logical field to storage keys, vector columns and combination rule."""
        model = self._owner()
        if isinstance(self.data, Parameters):
            if self.key is None:
                if name == "gravity":
                    return [(model, None, name)], None, "single"
                prefix, _, field = name.partition("_")
                # Filter after ordering so bulk columns agree with model handles.
                entities: Sequence[Any]
                if prefix == "link":
                    entities = tuple(layout.link for layout in model.link_layouts)
                elif prefix == "joint":
                    keys = [
                        (model, joint, field)
                        for joint in model._scalar_joint_layouts
                        if (model, joint, field) in self.data._leaves
                    ]
                    if not keys:
                        raise ValueError(f"Unknown parameter {name}")
                    return keys, None, "stack"
                else:
                    entities = {
                        "inertia": model.spec.inertias,
                        "actuator": model.spec.actuators,
                    }.get(prefix, ())
                key = tuple(
                    item
                    for item in entities
                    if (model, item, field) in self.data._leaves
                )
                if not key:
                    raise ValueError(f"Unknown parameter {name}")
                selection = model.parameters[key]
            else:
                selection, field = self.key, name
            if field.startswith("custom:"):
                selection.custom_parameter(field[7:])
            else:
                sm.ParameterRef(selection, field)
            return (
                [(model, item.spec, field) for item in selection.entities],
                None,
                "stack" if selection.keep_entity_axis else "single",
            )
        if isinstance(self.data, Control):
            if name == "u":
                drives = model.spec.actuators
                if self.key is not None:
                    drives = tuple(item.spec for item in self.key.items)
            elif self.key is None:
                drives = tuple(
                    item for item in model.spec.actuators if item.name == name
                )
                if len(drives) != 1:
                    raise ValueError(f"Unknown or ambiguous command {name}")
            else:
                raise ValueError(f"Unknown control field {name}")
            if not drives:
                return [(model, None, "u")], None, "single"
            return [(model, drive, "u") for drive in drives], None, "concat"
        if name not in ("q", "v", "actuator_state", "time"):
            raise ValueError(f"Unknown state field {name}")
        columns = None if self.key is None else self._indices(name + "_indices")
        return [(model, None, name)], columns, "single"

    def _indices(self, name: str) -> tuple:
        model = self._owner()
        selected = self.key
        if name in ("q_indices", "q_offsets") and isinstance(self.data, State):
            # A free root stores a quaternion but uses three angular directions.
            # The leaf width survives JAX transformations and heterogeneous gathers.
            width = self.data._leaves[model, None, "q"].shape[-1]
            if width == model.num_generalized_velocities:
                name = "v_" + name[2:]
            elif width != model.num_generalized_coordinates:
                raise ValueError("Invalid configuration width for this model")
        if not hasattr(selected, name):
            raise ValueError(f"Incompatible selection for {name}")
        return getattr(selected, name)

    def __getattr__(self, name: str) -> Any:
        """Read a physical field by its public name.

        Args:
            name: Field name.

        Returns:
            Native array or selected column metadata.
        """
        if name.startswith("_"):
            raise AttributeError(name)
        if name.endswith(("_indices", "_offsets")):
            return self._indices(name)
        return self._read(name)

    def custom_parameter(self, name: str) -> Any:
        """Read a custom model field.

        Args:
            name: Registered parameter name.

        Returns:
            Native array with the source world axis.
        """
        return self._read("custom:" + name)

    def _rows(self) -> tuple | None:
        if self.ids is None:
            return None
        group = self.data.runtime.groups[self._owner()]
        return tuple(group.index(i) for i in self.ids)

    def _read(self, name: str) -> Any:
        keys, columns, mode = self._fields(name)
        ops = self.data.runtime._ops
        values = [ops.gather(self.data._leaves[k], self._rows(), columns) for k in keys]
        if mode == "single" or mode == "concat" and len(values) == 1:
            return values[0]
        return ops.combine(values, mode)

    def set(self, **fields: Any) -> Data:
        """Replace selected inputs without modifying their source.

        Args:
            **fields: Named native arrays with a leading world axis.

        Returns:
            New complete container sharing untouched leaves.
        """
        return self._update(fields, False)

    def assign(self, **fields: Any) -> None:
        """Copy values into existing Warp buffers.

        Args:
            **fields: Named native arrays in request order.
        """
        if self.data.runtime.backend != "warp":
            raise TypeError("In-place assignment requires Warp")
        self._update(fields, True)

    def _update(self, fields: dict, mutable: bool) -> Data:
        run = self.data.runtime
        ops = run._ops
        group = run.groups[self._owner()]
        updates = {}
        for name, value in fields.items():
            keys, columns, mode = self._fields(name)
            ops.validate(run, value, name)
            shapes = [self.data._leaves[k].shape[1:] for k in keys]
            shape = shapes[0]
            if columns is not None:
                shape = (len(columns),)
            elif mode == "stack":
                shape = (len(keys), *shape)
            elif mode == "concat":
                shape = (sum(s[0] for s in shapes),)
            if (
                value.shape[1:] != shape
                or not value.shape
                or value.shape[0] not in (1, len(self.world_ids))
            ):
                raise ValueError(
                    f"{name}: expected (1 or {len(self.world_ids)}, {shape}), got {value.shape}"
                )
            start = 0
            for k, tail in zip(keys, shapes, strict=True):
                if k in updates:
                    raise ValueError(f"Overlapping writes for {name}")
                source = self.data._leaves[k]
                part = (
                    ops.extract(value, start, tail)
                    if len(keys) > 1 or mode == "stack"
                    else value
                )
                start += int(np.prod(tail))
                if (
                    mutable
                    and source.shape[0] == 1
                    and (part.shape[0] > 1 or self.ids is not None and len(group) > 1)
                ):
                    raise ValueError("Cannot promote shared storage in place")
                updates[k] = (source, part, columns)
        leaves = self.data._leaves.copy()
        for key, (source, part, cols) in updates.items():
            leaves[key] = ops.update(
                source,
                part,
                len(group),
                self._rows(),
                cols,
                mutable,
                isinstance(self.data, State),
            )
        return type(self.data)(run, leaves)


def expand_fields(ref: sm.ParameterRef) -> tuple[sm.ParameterRef, ...]:
    """Resolve the entity axis of a parameter reference in user order.

    Args:
        ref: One or several fields on the same model.

    Returns:
        One scalar-entity reference for each selected owner.
    """
    if not ref.selection.keep_entity_axis:
        return (ref,)
    return tuple(
        sm.ParameterRef(ref.owner.parameters[item], ref.name, ref.is_custom)
        for item in ref.selection.entities
    )


def field_key(ref: sm.ParameterRef) -> tuple:
    """Identify the physical leaf selected by one typed parameter.

    Args:
        ref: Reference obtained from model.parameters.

    Returns:
        Owning model, entity specification and field name, in storage order.

    Raises:
        ValueError: If the reference does not select a single entity.
    """
    if not isinstance(ref, sm.ParameterRef) or ref.selection.keep_entity_axis:
        raise ValueError("Supply a parameter reference for a single entity")
    item = ref.selection.entities[0]
    return item.owner, item.spec, "custom:" + ref.name if ref.is_custom else ref.name


_DataT = TypeVar("_DataT", bound=Data)


def _tangent(
    data: _DataT, fields: Mapping[sm.ParameterRef | str | tuple, Any]
) -> _DataT:
    """Create a zero-filled direction with prescribed active leaves.

    Args:
        data: Primal array container.
        fields: Mapping from typed references or state field names to directions.

    Returns:
        A matching native container with the same source row counts.

    Raises:
        ValueError: If a key or direction shape differs from the source.
    """
    run = data.runtime
    leaves = {k: run._ops.products.zeros_like(v) for k, v in data._leaves.items()}
    assigned: set[tuple] = set()
    for field, value in fields.items():
        if isinstance(data, Parameters):
            references = expand_fields(field)
            keys = tuple(field_key(ref) for ref in references)
            if not assigned.isdisjoint(keys):
                raise ValueError("Duplicate parameter direction")
            assigned.update(keys)
            if field.selection.keep_entity_axis:
                run._ops.validate(run, value, "tangent")
                if value.shape[1:] != field.shape:
                    raise ValueError("Tangent shape must match parameter selection")
                width = int(np.prod(field.shape[1:]))
                for i, (key, ref) in enumerate(zip(keys, references, strict=True)):
                    if key not in leaves or leaves[key].shape[0] != value.shape[0]:
                        raise ValueError("Tangent shape must match source rows")
                    leaves[key] = run._ops.extract(value, i * width, ref.shape)
                continue
            key = keys[0]
        elif isinstance(field, str) and len(run.groups) == 1:
            key = run.models[0], None, field
            if (
                field in [d.name for d in run.models[0].spec.actuators]
                and key not in leaves
            ):
                key = next(k for k in leaves if getattr(k[1], "name", None) == field)
        else:
            key = field
        if key not in leaves:
            raise ValueError("Unknown or foreign tangent field")
        run._ops.validate(run, value, "tangent")
        if value.shape != leaves[key].shape:
            raise ValueError(f"Tangent shape must match source {leaves[key].shape}")
        leaves[key] = value
    return type(data)(run, leaves)
