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

from .... import model as sm
from ... import mechanics as mech
from ...mechanics import DynamicsTerms
from ...mechanics import layout as offsets
from ...runtime import ModelRuntime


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
        shape = mech.output_shape(name, count, n, grid.shape[1:])
        for samples in grid.reshape(grid.shape[0], -1).T:
            add(mount, samples)
    else:
        if target is not None:
            raise TypeError("Unexpected frame")
        shape = mech.output_shape(name, count, n)
        if rod:
            grid = model.link_layouts[0].quadrature
            assert grid is not None
            tip = mech.site(model, model.spec.root.tip)
            for coord, weight in zip(grid.fractions, grid.weights, strict=True):
                add(tip, coord, weight=weight)
        for i, (_, mount) in enumerate(mech.bodies(model)):
            add(
                mount,
                mount.coordinate,
                (offsets.ROD_END if rod else offsets.JOINTS_END)
                + offsets.BODY_WIDTH * i,
            )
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
        size = (
            offsets.ROD_END if active else offsets.JOINTS_END
        ) + offsets.BODY_WIDTH * len(mech.bodies(model))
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
