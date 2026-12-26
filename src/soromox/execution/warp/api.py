"""Native device contract for downstream mechanics solvers.

The runtime owns the layouts. Callers own parameters, state, results and any
explicit workspace. Reuse workspace sequentially on the same device stream.
Each evaluation refreshes physical fields from the supplied operands.
"""

from dataclasses import dataclass
from math import prod
from typing import Any

import numpy as np
import warp as wp

from ... import model as sm
from .. import mechanics as mech
from ..arrays import Control, Parameters, State
from ..mechanics import DynamicsTerms
from ..runtime import ModelRuntime
from .mechanics import kernels
from .status import WarpStatus


@dataclass(frozen=True)
class Layout:
    """Describe one dense group in caller world order.

    Args:
        model: Owner of the coordinate and actuator maps.
        world_ids: Original global row IDs.
        shape: Native shape or named DynamicsTerms shapes including world rows.
        fields: Ordered physical inputs used by mechanics.
    """

    model: sm.Model
    world_ids: tuple[int, ...]
    shape: tuple[int, ...] | DynamicsTerms[tuple[int, ...]]
    fields: tuple


@dataclass(frozen=True)
class _Buffers:
    layout: Layout
    rows: wp.array
    active: wp.array
    tip: wp.vec3d
    sites: wp.array
    coupling: wp.array
    packed: wp.array
    result: wp.array
    codes: wp.array


@dataclass(frozen=True)
class Workspace:
    """Reusable scratch for one operation and a fixed frame selection.

    Args:
        runtime: Owning device and world order.
        name: Query name.
        target: Frame or per-model frame mapping.
        groups: Native buffers by model.
        codes: Scratch codes in global order.
    """

    runtime: ModelRuntime
    name: str
    target: Any
    groups: dict
    codes: wp.array


def _describe(
    model: sm.Model, ids: tuple[int, ...], name: str, target: sm.Frame | None
) -> tuple[Layout, np.ndarray]:
    """Encode frames, resolved quadrature and body offsets once per binding.

    Args:
        model: One homogeneous build.
        ids: Its global world indices.
        name: Bound operation.
        target: Optional frame and sample grid.

    Returns:
        Output description and packed site rows in group order.
    """
    n = model.num_generalized_velocities
    rod = bool(mech.components(model))
    count = len(ids)
    rows = []

    def add(site: mech.Site, coord: Any, base: int = -1, weight: float = 0.0) -> None:
        """Append one frame to the host site table.

        Args:
            site: Body or material attachment.
            coord: Absolute or fractional coordinates of the frame.
            base: Body offset in each packed row, negative for distributed mass.
            weight: Quadrature coefficient on the normalized interval.

        Returns:
            None. Append one record for each world to rows.
        """
        block = np.zeros((count, 17))
        block[:, 0] = site.depth
        block[:, 1] = coord
        block[:, 2] = site.fraction
        block[:, 3:6] = site.transform.xyz
        block[:, 6:15] = np.ravel(site.transform.rotation)
        block[:, 15] = base
        block[:, 16] = weight
        rows.append(block)

    shape: tuple[int, ...] | DynamicsTerms[tuple[int, ...]]
    if name in mech.KINEMATICS:
        if target is None:
            raise TypeError("Supply a target Frame")
        mount = mech.site(model, target)
        grid = np.atleast_1d(mount.coordinate)
        if grid.shape[0] not in (1, count):
            raise ValueError("Incorrect number of frame rows")
        tail = (4, 4) if name == "forward_kinematics" else (6, n)
        shape = (count, *grid.shape[1:], *tail)
        for samples in grid.reshape(grid.shape[0], -1).T:
            add(mount, samples)
    else:
        if target is not None:
            raise TypeError("Unexpected frame")
        vector = (count, n)
        matrix = (count, n, n)
        if name == "dynamics_terms":
            shape = DynamicsTerms(matrix, vector, vector, vector)
        else:
            shape = matrix if name == "inertia_matrix" else vector
        if rod:
            grid = model.link_layouts[0].quadrature
            assert grid is not None
            tip = mech.site(model, model.spec.root.tip)
            for coord, weight in zip(grid.fractions, grid.weights, strict=True):
                add(tip, coord, weight=weight)
        for i, (_, mount) in enumerate(mech.bodies(model)):
            add(mount, mount.coordinate, (16 if rod else 17) + 13 * i)
    return Layout(model, ids, shape, tuple(mech.fields(model))), np.stack(rows, axis=1)


def _descriptions(
    runtime: ModelRuntime, name: str, target: Any
) -> list[tuple[Layout, np.ndarray]]:
    """Resolve the device contract for all groups before launching.

    Args:
        runtime: Warp runtime owning all groups.
        name: Mechanical query.
        target: Frame, model to frame mapping or None.

    Returns:
        Descriptions in first occurrence order, one per built model.
    """
    if runtime.backend != "warp":
        raise ValueError("Warp runtime required")
    runtime.query(name)
    if isinstance(target, dict) and target.keys() != runtime.groups.keys():
        raise ValueError("Expected one frame per model")
    return [
        _describe(m, ids, name, target[m] if isinstance(target, dict) else target)
        for m, ids in runtime.groups.items()
    ]


def layouts(
    runtime: ModelRuntime, name: str, *, target: Any = None
) -> tuple[Layout, ...]:
    """Resolve dimensions before allocating device memory.

    Args:
        runtime: Prepared Warp runtime.
        name: Query name.
        target: Frame for a pose or Jacobian.

    Returns:
        One descriptor per distinct build.
    """
    return tuple(desc for desc, _ in _descriptions(runtime, name, target))


def allocate_output(runtime: ModelRuntime, name: str, *, target: Any = None) -> Any:
    """Allocate outputs in the runtime precision.

    Args:
        runtime: Prepared Warp runtime.
        name: Query name.
        target: Frame for a pose or Jacobian.

    Returns:
        A native array or a DynamicsTerms container of four independent
        arrays. Mixed batches return a dictionary keyed by model.
    """

    def empty(shape: tuple[int, ...]) -> wp.array:
        """Allocate one output field.

        Args:
            shape: Dimensions including the local world axis.

        Returns:
            Independent native storage on the runtime device.
        """
        return wp.empty(shape, dtype=getattr(wp, runtime.dtype), device=runtime.device)

    outputs: dict[sm.Model, Any] = {}
    for desc in layouts(runtime, name, target=target):
        if isinstance(desc.shape, DynamicsTerms):
            outputs[desc.model] = DynamicsTerms(
                *(empty(getattr(desc.shape, key)) for key in mech.TERM_NAMES)
            )
        else:
            outputs[desc.model] = empty(desc.shape)
    return next(iter(outputs.values())) if len(outputs) == 1 else outputs


def allocate_workspace(
    runtime: ModelRuntime, name: str, *, target: Any = None
) -> Workspace:
    """Allocate double precision assembly scratch on the runtime device.

    Args:
        runtime: Prepared Warp runtime.
        name: Query name.
        target: Frame for a pose or Jacobian.

    Returns:
        Reusable workspace with independent group buffers.
    """
    device = runtime.device
    groups = {}
    for layout, sites in _descriptions(runtime, name, target):
        model = layout.model
        active = mech.components(model)
        n = model.num_generalized_velocities
        count = len(layout.world_ids)
        size = (16 if active else 17) + 13 * len(mech.bodies(model))
        if active:
            tip = (0.0, 0.0, 0.0)
        else:
            assert model.spec.root.tip_transform is not None
            tip = model.spec.root.tip_transform.xyz
        width = (
            n * n + 3 * n
            if isinstance(layout.shape, DynamicsTerms)
            else prod(layout.shape[1:])
        )
        groups[model] = _Buffers(
            layout,
            wp.array(layout.world_ids, dtype=wp.int32, device=device),
            wp.array(np.asarray(active, np.int32), device=device),
            wp.vec3d(*tip),
            wp.array(sites, dtype=wp.float64, device=device),
            wp.array(mech.coupling(model), dtype=wp.float64, device=device),
            wp.empty((count, size + 3 * n), dtype=wp.float64, device=device),
            wp.empty((count, width), dtype=wp.float64, device=device),
            wp.empty(count, dtype=wp.int32, device=device),
        )
    return Workspace(
        runtime,
        name,
        dict(target) if isinstance(target, dict) else target,
        groups,
        wp.empty(runtime.num_worlds, dtype=wp.int32, device=device),
    )


def _launch(
    group: _Buffers,
    params: Parameters,
    state: State,
    vector: Any,
    output: Any,
    operation: int,
    global_codes: wp.array,
) -> None:
    """Refresh operands and evaluate a single homogeneous group.

    Args:
        group: Workspace for the current group.
        params: Physical fields on the runtime device.
        state: State for all worlds.
        vector: Load or desired acceleration, global or keyed by model.
        output: Validated group destination.
        operation: Mechanical operation ID.
        global_codes: Diagnostic scratch in global world order.

    Returns:
        None. Enqueue writes to output and global_codes on the current stream.
    """
    model = group.layout.model
    device = group.packed.device
    n = model.num_generalized_velocities
    count = len(group.layout.world_ids)
    first = 0

    def put(value: wp.array, global_rows: bool = False) -> None:
        """Append a field to the workspace.

        Args:
            value: Native field with one shared row or one row per world.
            global_rows: Gather by global ID instead of local group index.

        Returns:
            None. Write the next columns and advance the offset.
        """
        nonlocal first
        width = prod(value.shape[1:])
        wp.launch(
            kernels.pack,
            dim=(count, width),
            inputs=[
                value.flatten(),
                width,
                first,
                value.shape[0] == 1,
                group.rows,
                global_rows,
            ],
            outputs=[group.packed],
            device=device,
        )
        first += width

    for key in group.layout.fields:
        put(params._leaves[key])
    offset = first
    put(state[model].q)
    put(state[model].v)
    if vector is None:
        group.packed[:, first:].zero_()
    elif isinstance(vector, dict):
        put(vector[model])
    else:
        put(vector, True)
    wp.launch(
        kernels.evaluate,
        dim=count,
        inputs=[
            group.packed,
            offset,
            n,
            group.active,
            group.tip,
            group.sites,
            group.coupling,
            operation,
        ],
        outputs=[group.result, group.codes],
        device=device,
    )
    wp.launch(
        kernels.scatter_codes,
        dim=count,
        inputs=[group.rows, group.codes],
        outputs=[global_codes],
        device=device,
    )
    offset = 0
    for dest in _arrays(output):
        width = prod(dest.shape[1:])
        source = group.result[:, offset : offset + width]
        target = dest.reshape((count, width))
        if dest.dtype == wp.float64:
            wp.copy(target, source)
        else:
            wp.launch(
                kernels.narrow,
                dim=source.shape,
                inputs=[source],
                outputs=[target],
                device=device,
            )
        offset += width


def _arrays(value: Any) -> tuple:
    """List arrays or shapes in the same order as the kernel output.

    Args:
        value: Single field or named dynamics terms.

    Returns:
        One field or the four fields in declaration order.
    """
    if isinstance(value, DynamicsTerms):
        return tuple(getattr(value, key) for key in mech.TERM_NAMES)
    return (value,)


def _storage(array: wp.array) -> tuple[int, int]:
    """Locate a contiguous numeric buffer.

    Args:
        array: Validated single or double precision array.

    Returns:
        First device address and exclusive upper bound in bytes.
    """
    return array.ptr, array.ptr + array.size * (8 if array.dtype == wp.float64 else 4)


def resolve(run: ModelRuntime, name: str) -> Any:
    """Bind a validated native operation.

    Args:
        run: Prepared runtime.
        name: Query name.

    Returns:
        Callable that refreshes the workspace and returns the original destination.
    """
    operation = mech.OPERATIONS.index(name) + 1

    def evaluate(
        params: Parameters,
        state: State,
        argument: Any = None,
        *,
        target: sm.Frame | dict | None = None,
        control: Control | None = None,
        tau: wp.array | dict | None = None,
        acceleration: wp.array | dict | None = None,
        out: Any = None,
        workspace: Workspace | None = None,
        status: WarpStatus | None = None,
    ) -> tuple[Any, WarpStatus]:
        """Validate all groups and evaluate their mechanical result.

        Args:
            params: Runtime physical fields.
            state: Input configurations and velocities.
            argument: Positional frame, command or prescribed acceleration.
            target: Frame selection for kinematics.
            control: Empty command array for unactuated forward dynamics.
            tau: Global or model-specific applied loads.
            acceleration: Global or model-specific desired accelerations.
            out: Optional independent arrays matching the operation layout.
            workspace: Reusable scratch for this query.
            status: Optional sticky diagnostics in caller world order.

        Returns:
            Original destination and updated diagnostics.

        Raises:
            TypeError: If a supplied operand has an unexpected type.
            ValueError: If a shape, owner or address range is incompatible.
        """
        target, vector = mech.inputs(
            run, name, params, state, argument, target, control, tau, acceleration
        )
        if workspace is None:
            workspace = allocate_workspace(run, name, target=target)
        elif (
            workspace.runtime is not run
            or workspace.name != name
            or workspace.target != target
        ):
            raise ValueError("Workspace does not match the query")
        if out is None:
            out = allocate_output(run, name, target=target)
        outputs = {run.models[0]: out} if len(run.groups) == 1 else out
        if not isinstance(outputs, dict) or outputs.keys() != run.groups.keys():
            raise ValueError("Supply one output per model")
        occupied = [
            _storage(x) for d in (params, state) for x in d._leaves.values() if x.size
        ]
        if vector is not None:
            values = vector.values() if isinstance(vector, dict) else (vector,)
            occupied.extend(_storage(x) for x in values)
        for model, group in workspace.groups.items():
            dest = outputs[model]
            if isinstance(dest, DynamicsTerms) != isinstance(
                group.layout.shape, DynamicsTerms
            ):
                raise TypeError(f"Expected matching output container for {name}")
            for field, shape in zip(
                _arrays(dest), _arrays(group.layout.shape), strict=True
            ):
                run._ops.validate(run, field, "out")
                start, end = _storage(field)
                if field.shape != shape or any(
                    start < stop and begin < end for begin, stop in occupied
                ):
                    raise ValueError(
                        f"Expected independent out buffer with shape {shape}"
                    )
                occupied.append((start, end))
        if status is None:
            status = run.status()
        if (
            not isinstance(status, WarpStatus)
            or status.code.device != run.device
            or status.code.size != run.num_worlds
        ):
            raise ValueError("Incompatible status buffer")
        for model, group in workspace.groups.items():
            _launch(
                group, params, state, vector, outputs[model], operation, workspace.codes
            )
        status.record(workspace.codes, operation)
        return out, status

    return evaluate
