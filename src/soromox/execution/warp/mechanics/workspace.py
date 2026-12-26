"""Native device contract for downstream mechanics solvers.

The runtime owns the layouts. Callers own parameters, state, results and any
explicit workspace. Reuse workspace sequentially on the same device stream.
Each evaluation refreshes physical fields from the supplied operands.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import prod
from typing import Any

import numpy as np
import warp as wp

from .... import model as sm
from ... import mechanics as mech
from ...mechanics import DynamicsTerms, serial
from ...mechanics import layout as offsets
from ...runtime import ModelRuntime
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
    world_ids: wp.array
    strain_indices: wp.array
    second_joint_position: wp.vec3d
    sites: wp.array
    joint_coupling: wp.array
    packed_params: wp.array
    result: wp.array
    status_codes: wp.array
    path: Path | None = None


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
) -> tuple[Layout, np.ndarray | serial.Traversal]:
    """Encode frames, resolved quadrature and body offsets once per binding.

    Args:
        model: One homogeneous build.
        world_ids: Its global world indices.
        name: Bound operation.
        target: Optional frame and sample grid.

    Returns:
        Output description and packed site rows in group order.
    """
    num_dofs = model.num_generalized_velocities
    rod = bool(mech.components(model))
    num_worlds = len(world_ids)
    rows = []

    def add(
        site: mech.Site, coordinate: Any, base: int = -1, weight: float = 0.0
    ) -> None:
        """Append one frame to the host site table.

        Args:
            site: Body or material attachment.
            coordinate: Absolute or fractional coordinates of the frame.
            base: Body offset in each packed row, negative for distributed mass.
            weight: Quadrature coefficient on the normalized interval.

        Returns:
            None. Append one record for each world to rows.
        """
        block = np.zeros((num_worlds, 17))
        block[:, 0] = site.joint_depth
        block[:, 1] = coordinate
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
        plan = serial.kinematics(model, num_worlds, target)
        shape = mech.output_shape(name, num_worlds, num_dofs, plan.sample_shape)
        return Layout(model, world_ids, shape, plan.fields), plan
    else:
        if target is not None:
            raise TypeError("Unexpected frame")
        shape = mech.output_shape(name, num_worlds, num_dofs)
        if rod:
            grid = model.link_layouts[0].quadrature
            assert grid is not None
            tip_site = mech.site(model, model.spec.root.tip)
            for coordinate, weight in zip(grid.fractions, grid.weights, strict=True):
                add(tip_site, coordinate, weight=weight)
        for i, (_, mount) in enumerate(mech.bodies(model)):
            add(
                mount,
                mount.coordinate,
                (offsets.ROD_END if rod else offsets.JOINTS_END)
                + offsets.BODY_WIDTH * i,
            )
    return Layout(model, world_ids, shape, tuple(mech.fields(model))), np.stack(
        rows, axis=1
    )


def _descriptions(
    runtime: ModelRuntime, name: str, target: Any
) -> list[tuple[Layout, np.ndarray | serial.Traversal]]:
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
        strain_indices = mech.components(model)
        num_dofs = model.num_generalized_velocities
        num_worlds = len(layout.world_ids)
        size = (
            offsets.ROD_END if strain_indices else offsets.JOINTS_END
        ) + offsets.BODY_WIDTH * len(mech.bodies(model))
        path = None
        if isinstance(sites, serial.Traversal):
            path = allocate_path(
                sites, num_worlds, num_dofs, device, name == "jacobian"
            )
            size = sites.width
            sites = np.zeros((1, 1, 1))
        if strain_indices or path is not None:
            second_joint_position = (0.0, 0.0, 0.0)
        else:
            assert model.spec.root.tip_transform is not None
            second_joint_position = model.spec.root.tip_transform.xyz
        width = (
            num_dofs * num_dofs + 3 * num_dofs
            if isinstance(layout.shape, DynamicsTerms)
            else prod(layout.shape[1:])
        )
        groups[model] = _Buffers(
            layout,
            wp.array(layout.world_ids, dtype=wp.int32, device=device),
            wp.array(np.asarray(strain_indices, np.int32), device=device),
            wp.vec3d(*second_joint_position),
            wp.array(sites, dtype=wp.float64, device=device),
            wp.array(mech.coupling(model), dtype=wp.float64, device=device),
            wp.empty(
                (num_worlds, size + 3 * num_dofs), dtype=wp.float64, device=device
            ),
            wp.empty((num_worlds, width), dtype=wp.float64, device=device),
            wp.empty(num_worlds, dtype=wp.int32, device=device),
            path,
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
