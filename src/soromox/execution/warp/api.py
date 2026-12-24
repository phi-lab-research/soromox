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
from ..runtime import ModelRuntime
from .mechanics import kernels
from .status import WarpStatus


@dataclass(frozen=True)
class Layout:
    """Describe one dense group in caller world order.

    Args:
        model: Owner of the coordinate and actuator maps.
        world_ids: Original global row IDs.
        shape: Native output shape including the row count.
        fields: Ordered physical inputs used by mechanics.
    """

    model: sm.Model
    world_ids: tuple[int, ...]
    shape: tuple[int, ...]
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


def _describe(model, ids, name, target):
    """Encode frames, resolved quadrature and body offsets once per binding."""
    n = model.num_generalized_velocities
    rod = bool(mech.components(model))
    count = len(ids)
    rows = []

    def add(site, coord, base=-1, weight=0.0):
        block = np.zeros((count, 17))
        block[:, 0] = site.depth
        block[:, 1] = coord
        block[:, 2] = site.fraction
        block[:, 3:6] = site.transform.xyz
        block[:, 6:15] = np.ravel(site.transform.rotation)
        block[:, 15] = base
        block[:, 16] = weight
        rows.append(block)

    if name in mech.KINEMATICS:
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
        shape = (count, n, n) if name == "inertia" else (count, n)
        if rod:
            grid = model.link_layouts[0].quadrature
            tip = mech.site(model, model.spec.root.tip)
            for coord, weight in zip(grid.fractions, grid.weights, strict=True):
                add(tip, coord, weight=weight)
        for i, (_, mount) in enumerate(mech.bodies(model)):
            add(mount, mount.coordinate, (16 if rod else 17) + 13 * i)
    return Layout(model, ids, shape, tuple(mech.fields(model))), np.stack(rows, axis=1)


def _descriptions(runtime, name, target):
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
        A native array or a dictionary keyed by distinct models.
    """
    outputs = {
        desc.model: wp.empty(
            desc.shape, dtype=getattr(wp, runtime.dtype), device=runtime.device
        )
        for desc in layouts(runtime, name, target=target)
    }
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
        tip = (0.0, 0.0, 0.0) if active else model.spec.root.tip_transform.xyz
        groups[model] = _Buffers(
            layout,
            wp.array(layout.world_ids, dtype=wp.int32, device=device),
            wp.array(np.asarray(active, np.int32), device=device),
            wp.vec3d(*tip),
            wp.array(sites, dtype=wp.float64, device=device),
            wp.array(mech.coupling(model), dtype=wp.float64, device=device),
            wp.empty((count, size + 3 * n), dtype=wp.float64, device=device),
            wp.empty((count, prod(layout.shape[1:])), dtype=wp.float64, device=device),
            wp.empty(count, dtype=wp.int32, device=device),
        )
    return Workspace(
        runtime,
        name,
        dict(target) if isinstance(target, dict) else target,
        groups,
        wp.empty(runtime.num_worlds, dtype=wp.int32, device=device),
    )


def _launch(group, params, state, tau, output, operation, global_codes):
    """Refresh operands and evaluate a single homogeneous group."""
    model = group.layout.model
    device = group.packed.device
    n = model.num_generalized_velocities
    count = len(group.layout.world_ids)
    first = 0

    def put(value, global_rows=False):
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
    if tau is None:
        group.packed[:, first:].zero_()
    else:
        put(tau, True)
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
    if output.dtype == wp.float64:
        wp.copy(output.flatten(), group.result.flatten())
    else:
        wp.launch(
            kernels.narrow,
            dim=group.result.shape,
            inputs=[group.result],
            outputs=[output.reshape(group.result.shape)],
            device=device,
        )


def _storage(array: wp.array) -> tuple[int, int]:
    """Return the half-open address range of a contiguous floating point array."""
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
        tau: wp.array | None = None,
        out: Any = None,
        workspace: Workspace | None = None,
        status: WarpStatus | None = None,
    ):
        if argument is not None:
            if name in mech.KINEMATICS:
                if target is not None:
                    raise TypeError("Duplicate target")
                target = argument
            elif control is None:
                control = argument
            else:
                raise TypeError("Duplicate control")
        mech.inputs(run, name, params, state, control, tau)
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
        if tau is not None:
            occupied.append(_storage(tau))
        for model, group in workspace.groups.items():
            dest = outputs[model]
            run._ops.validate(run, dest, "out")
            start, end = _storage(dest)
            if dest.shape != group.layout.shape or any(
                start < stop and begin < end for begin, stop in occupied
            ):
                raise ValueError(
                    f"Expected independent out buffer with shape {group.layout.shape}"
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
                group, params, state, tau, outputs[model], operation, workspace.codes
            )
        status.record(workspace.codes, operation)
        return out, status

    return evaluate
