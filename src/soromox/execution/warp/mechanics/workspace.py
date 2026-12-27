"""Native device contract for downstream mechanics solvers.

The runtime owns the layouts. Callers own parameters, state, results and any
explicit workspace. Reuse workspace sequentially on the same device stream.
Each evaluation refreshes physical fields from the supplied operands.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from math import prod
from typing import Any

import warp as wp

from .... import model as sm
from ... import mechanics as mech
from ...mechanics import DynamicsTerms, serial
from ...mechanics import layout as offsets
from ...queries import UnsupportedQueryError
from ...runtime import ModelRuntime
from ..fields import bind_fields
from .assembly import Dynamics
from .kinematics import Motion, Path, Vec6d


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
    bind_params: Callable
    config_start: int
    world_ids: wp.array
    path: Path
    dynamics: Dynamics | None
    packed_params: wp.array
    result: wp.array
    status_codes: wp.array


@dataclass(frozen=True)
class Workspace:
    """Reusable scratch for one operation and a fixed frame selection.

    Args:
        runtime: Owning device and world order.
        name: Query name.
        target: Frame or per-model frame mapping.
        groups: Native buffers by model.
        status_codes: Scratch codes in global order.
    """

    runtime: ModelRuntime
    name: str
    target: Any
    groups: dict
    status_codes: wp.array


def _describe(
    model: sm.Model, world_ids: tuple[int, ...], name: str, target: sm.Frame | None
) -> tuple[Layout, offsets.Dynamics | serial.Traversal]:
    """Encode frames, resolved quadrature and body offsets once per binding.

    Args:
        model: One homogeneous build.
        world_ids: Its global world indices.
        name: Bound operation.
        target: Optional frame and sample grid.

    Returns:
        Output description and packed site rows in group order.
    """
    num_worlds = len(world_ids)
    if name in mech.KINEMATICS:
        if target is None:
            raise TypeError("Supply a target Frame")
        path = serial.kinematics(model, num_worlds, target)
        description: serial.Traversal | offsets.Dynamics = path
    else:
        if target is not None:
            raise TypeError("Unexpected frame for a dynamics query")
        description = offsets.dynamics(model, num_worlds)
        path = description.path
    shape = mech.output_shape(
        name, num_worlds, model.num_generalized_velocities, path.sample_shape
    )
    return Layout(model, world_ids, shape, path.fields), description


def _descriptions(
    runtime: ModelRuntime, name: str, target: Any
) -> list[tuple[Layout, offsets.Dynamics | serial.Traversal]]:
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
    if name not in mech.OPERATIONS:
        raise UnsupportedQueryError(f"No mechanical workspace for query: {name}")
    runtime.query(name)
    if isinstance(target, dict) and target.keys() != runtime.groups.keys():
        raise ValueError("Expected one frame per model")
    return [
        _describe(m, world_ids, name, target[m] if isinstance(target, dict) else target)
        for m, world_ids in runtime.groups.items()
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

    return _allocate_output(runtime, layouts(runtime, name, target=target))


def _allocate_output(runtime: ModelRuntime, descriptions: Iterable[Layout]) -> Any:
    """Allocate independent results from already resolved group shapes.

    Args:
        runtime: Precision and device owner.
        descriptions: One layout for each model group.

    Returns:
        A new array, term container or mapping in model order.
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
    for desc in descriptions:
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
        num_dofs = model.num_generalized_velocities
        num_worlds = len(layout.world_ids)
        dynamics = None
        if isinstance(sites, offsets.Dynamics):
            plan = sites.path
            dynamics = Dynamics()
            dynamics.rest_energy = sites.rest_energy
            dynamics.compute_stiffness = False
            dynamics.sites = wp.array(sites.sites, dtype=wp.float64, device=device)
            dynamics.joints = wp.array(sites.joints, dtype=wp.int32, device=device)
            dynamics.impedance = wp.array(
                sites.impedance, dtype=wp.float64, device=device
            )
            dynamics.terms = wp.empty(  # type: ignore[assignment]
                (num_worlds, num_dofs * num_dofs + 3 * num_dofs),
                dtype=wp.float64,
                device=device,
            )
        else:
            plan = sites
        path = allocate_path(
            plan, num_worlds, num_dofs, device, name != "forward_kinematics"
        )
        size = plan.width
        width = (
            num_dofs * num_dofs + 3 * num_dofs
            if isinstance(layout.shape, DynamicsTerms)
            else prod(layout.shape[1:])
        )
        groups[model] = _Buffers(
            layout,
            bind_fields(runtime, layout.fields),
            size,
            wp.array(layout.world_ids, dtype=wp.int32, device=device),
            path,
            dynamics,
            wp.empty(
                (num_worlds, size + 2 * num_dofs + model.num_generalized_coordinates),
                dtype=wp.float64,
                device=device,
            ),
            wp.empty((num_worlds, width), dtype=wp.float64, device=device),
            wp.empty(num_worlds, dtype=wp.int32, device=device),
        )
    return Workspace(
        runtime,
        name,
        dict(target) if isinstance(target, dict) else target,
        groups,
        wp.empty(runtime.num_worlds, dtype=wp.int32, device=device),
    )


def allocate_path(
    plan: serial.Traversal,
    num_worlds: int,
    num_dofs: int,
    device: Any,
    compute_columns: bool,
) -> Path:
    """Upload static descriptors and preallocate reusable spatial buffers.

    Args:
        plan: Resolved mechanical path.
        num_worlds: Local world count.
        num_dofs: Active velocity width.
        device: Warp device.
        compute_columns: Allocate velocity columns.

    Returns:
        Device arrays shared across evaluations.
    """
    path = Path()
    path.steps = wp.array(plan.steps, dtype=wp.float64, device=device)
    path.coordinates = wp.array(plan.coordinates, dtype=wp.float64, device=device)
    path.components = wp.array(plan.components, dtype=wp.int32, device=device)
    path.targets = wp.array(plan.targets, dtype=wp.int32, device=device)
    path.poses = wp.empty(  # type: ignore[assignment]
        (num_worlds, len(plan.steps)), dtype=Motion, device=device
    )
    path.columns = wp.empty(  # type: ignore[assignment]
        (num_worlds, len(plan.steps), max(1, num_dofs) if compute_columns else 1),
        dtype=Vec6d,
        device=device,
    )
    return path
