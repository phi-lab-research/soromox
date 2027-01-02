"""Native device contract for downstream mechanics solvers.

The runtime owns the layouts. Callers own parameters, state, results and any
explicit workspace. Reuse workspace sequentially on the same device stream.
Each evaluation refreshes physical fields from the supplied operands.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import cached_property
from math import prod
from typing import Any
from weakref import ReferenceType, ref

import numpy as np
import warp as wp

from .... import model as sm
from ... import mechanics as mech
from ...integration.fixed import FixedStepIntegrator
from ...mechanics import DynamicsTerms, traversal
from ...mechanics import layout as offsets
from ...mechanics.blocks import BlockSchedule, elimination_schedule
from ...mechanics.queries import (
    DERIVED_MATRICES,
    EFFORT_QUERIES,
    ENERGIES,
    FORCE_COMPONENTS,
)
from ...mechanics.strain import StrainMap, strain_map
from ...queries import UnsupportedQueryError
from ...runtime import ModelRuntime
from ..fields import bind_fields
from ..math.spatial import Vec6d
from ..scheduling.cuda.streams import current_stream
from .coordinate_impedance import (
    CoordinateImpedanceWorkspace,
    allocate_impedance_workspace,
)
from .cuda.scheduling import (
    CudaMechanicsBatch,
    bind_cuda_assembly,
    bind_cuda_trees,
    bind_strain_evaluation,
)
from .cuda.workspace import (
    CudaDenseStages,
    CudaRecursiveStages,
    allocate_cuda_dense_stages,
    allocate_cuda_tree_stages,
    use_cuda_projection,
)
from .mechanical_properties import (
    ATTACHED_BODY,
    MATERIAL_SECTION,
    RIGID_AGGREGATE,
    DynamicsWorkspace,
    MassProperties,
    SectionProperties,
)
from .motion import MotionWorkspace, PlanarMotion, SpatialMotion, StrainIncrement
from .recursive import (
    PlanarRecursiveFactors,
    SpatialRecursiveFactors,
    allocate_recursive_factors,
)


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
class _StrainBuffers:
    """Basis and diagnostics for material samples independent of pose traversal."""

    layout: Layout
    """Output dimensions and reference strain field."""
    link: sm.Link
    """Owner of the selected strain coordinates."""
    basis: wp.array
    """Shared or per-world weights, flattened over the sample and strain axes."""
    world_ids: wp.array
    """Scatter indices in global order."""
    status_codes: wp.array
    """Group diagnostics before global scatter."""


@dataclass(frozen=True)
class _MechanicsBuffers:
    """Hold reusable native buffers for one model group on a single stream.

    Args:
        layout: Group metadata and output dimensions.
        bind_params: Accessor for the current parameter buffers.
        config_start: First configuration column in the packed inputs.
        world_ids: Mapping from group rows to caller world indices.
        motion_workspace: Traversal and motion scratch.
        dynamics_workspace: Mass and force buffers, absent for kinematics.
        packed_params: Packed inputs refreshed before each evaluation.
        result: Group output in native storage.
        status_codes: First failure code per local world.
        factors: Local factors for direct recursive forward dynamics.
        cuda_dense_stages: Optional CUDA scratch for dense projection.
        cuda_recursive_stages: Optional CUDA schedules for recursive forward dynamics.
        impedance_workspace: Reduced impedance factors for coupled recursive steps.
        dof_indices: Model columns for a compact frame query, otherwise None.
        metric_grid_start: First shared interval for metric frames, or zero.
        closure_frames: Pose nodes and optional recursive column sources by frame.
        cuda_frame_valid: Per-increment validity for a single deformable frame path.
        coupled_blocks: Whether implicit impedance changes the recursive partition.
        cuda_strain: Component evaluation shared by motion and passive forces.
        bound_commands: Cached execution on stable internal arrays.
    """

    layout: Layout
    """Static shape and physical field order."""
    bind_params: Callable
    """Rebinds native field views after parameter replacement."""
    config_start: int
    """Scalar offset into each packed row."""
    world_ids: wp.array
    """Scatter indices in global order."""
    motion_workspace: MotionWorkspace
    """Device descriptors and private motion buffers."""
    dynamics_workspace: DynamicsWorkspace | None
    """Group scratch for assembly and recursive solves."""
    packed_params: wp.array
    """One row per local world."""
    result: wp.array | None
    """Double precision scratch, omitted when a kernel writes the destination directly."""
    status_codes: wp.array
    """Group diagnostics before global scatter."""
    factors: SpatialRecursiveFactors | PlanarRecursiveFactors | None
    """Private recursive factors for this model group."""
    cuda_dense_stages: CudaDenseStages | None
    """Scratch buffers for dense CUDA projection and assembly."""
    cuda_recursive_stages: CudaRecursiveStages | None
    """Branch schedules and diagnostics for recursive CUDA execution."""
    impedance_workspace: CoordinateImpedanceWorkspace | None
    """Impedance directions and per-world reduced solve scratch."""
    dof_indices: wp.array | None
    """Velocity column map for frame gathering and Jacobian scatter."""
    metric_grid_start: int = 0
    """First shared interval for metric frames, or zero."""
    closure_frames: dict[sm.Frame, tuple[int, wp.array | None]] = field(
        default_factory=dict
    )
    """Pose node and optional (node, slot) map for each closure Jacobian."""
    cuda_frame_valid: wp.array | None = None
    """Flags for parallel frame evaluation on CUDA, indexed by increment and world."""
    coupled_blocks: bool = False
    """Implicit coupling changes the partition used by physical projection."""
    cuda_strain: CudaMechanicsBatch | None = None
    """Retain the direct layout’s sampled component table and launch."""
    bound_commands: dict[int, Callable[[], None]] = field(
        default_factory=dict, compare=False
    )
    """Commands keyed by operation, valid only for this workspace."""

    def bind_projection(self, owner: _MechanicsBuffers | None) -> _MechanicsBuffers:
        """Share physical contributions only inside a single prepared rollout.

        Args:
            owner: Projection storage to consume, or None to allocate it.

        Returns:
            Private command bindings. Fused kernels also share poses and
            columns. Parallel CUDA kernels preserve their own local increments.
        """
        source = self.dynamics_workspace
        assert source is not None
        descriptor = DynamicsWorkspace()
        for name in DynamicsWorkspace.vars:
            setattr(descriptor, name, getattr(source, name))
        motion = self.motion_workspace
        tree = self.cuda_recursive_stages
        if owner is None:
            worlds = len(self.layout.world_ids)
            model = self.layout.model
            device = self.packed_params.device
            descriptor.projected_configuration = wp.empty(
                (worlds, model.num_generalized_coordinates),
                dtype=wp.float64,
                device=device,
            )
            descriptor.reuse_inertia = wp.empty(worlds, dtype=int, device=device)
            if not source.recursive:
                descriptor.projected_matrix = wp.empty(
                    (worlds, model.num_generalized_velocities**2),
                    dtype=wp.float64,
                    device=device,
                )
        else:
            projected = owner.dynamics_workspace
            descriptor.projected_configuration = projected.projected_configuration
            descriptor.projected_matrix = projected.projected_matrix
            descriptor.reuse_inertia = projected.reuse_inertia
            if tree is not None:
                tree = replace(
                    tree, projected_sites=owner.cuda_recursive_stages.projected_sites
                )
            elif self.cuda_dense_stages is None:
                motion = owner.motion_workspace
        return replace(
            self,
            dynamics_workspace=descriptor,
            motion_workspace=motion,
            cuda_recursive_stages=tree,
            bound_commands={},
        )

    @cached_property
    def projection_motion(self) -> _MechanicsBuffers | None:
        """Bind motion scratch used from the first position check through factorization.

        Returns:
            A staged CUDA traversal or a CPU traversal covered by the closure
            paths. Return None to keep independent frame evaluation.
        """
        if not self.closure_frames:
            return None
        if self.packed_params.device.is_cuda:
            if self.cuda_dense_stages is None and self.cuda_recursive_stages is None:
                return None
            return self
        # Avoid walking unrelated subtrees at every CPU Newton correction.
        model = self.layout.model
        covered = set()
        for frame in self.closure_frames:
            if frame.binding not in (
                sm.FrameBinding.TIP,
                sm.FrameBinding.FRACTION,
                sm.FrameBinding.ABSCISSA,
            ):
                continue
            index = model[frame.owner].index
            while index is not None and index not in covered:
                covered.add(index)
                index = model.link_layouts[index].parent_index
        if len(covered) != len(model.link_layouts):
            return None
        descriptor = DynamicsWorkspace()
        for name in DynamicsWorkspace.vars:
            setattr(descriptor, name, getattr(self.dynamics_workspace, name))
        descriptor.projection_motion_codes = self.status_codes
        return replace(self, dynamics_workspace=descriptor, bound_commands={})

    @cached_property
    def physical_inertia(self) -> _MechanicsBuffers:
        """Bind factorization commands to the ordinary dynamics scratch.

        Returns:
            A private descriptor sharing all arrays on the same stream.
            Captured forward commands keep their original descriptor values.
        """
        source = self.dynamics_workspace
        assert source is not None and not source.dt and self.impedance_workspace is None
        descriptor = DynamicsWorkspace()
        for name in DynamicsWorkspace.vars:
            setattr(descriptor, name, getattr(source, name))
        descriptor.inertia_only = True
        group = replace(self, dynamics_workspace=descriptor, bound_commands={})
        if self.cuda_strain is not None:
            group = replace(group, cuda_strain=bind_strain_evaluation(group))
        return group


observe_solve: ContextVar[Callable[[_MechanicsBuffers], None] | None] = ContextVar(
    "observe_solve", default=None
)
"""A scoped observer for forward solves during linearization."""


@dataclass(frozen=True)
class Workspace:
    """Reusable scratch for one operation and a fixed frame selection.

    Args:
        runtime: Owning device and world order.
        name: Query name.
        target: Frame or per-model frame mapping.
        groups: Native buffers by model.
        status_codes: Scratch codes in global order.
        _cuda_batch: Shared CUDA ranges for compatible groups.
        _step: Owner of implicit scratch, absent for ordinary queries.
    """

    runtime: ModelRuntime
    name: str
    target: Any
    groups: dict[sm.Model, _MechanicsBuffers | _StrainBuffers]
    status_codes: wp.array
    _cuda_batch: CudaMechanicsBatch | None = field(
        default=None, repr=False, compare=False
    )
    _step: ReferenceType[FixedStepIntegrator] | None = field(
        default=None, repr=False, compare=False
    )


def _describe(
    model: sm.Model,
    world_ids: tuple[int, ...],
    name: str,
    target: sm.Frame | None,
    frame_rows: tuple[int, ...] | None = None,
) -> tuple[Layout, offsets.DynamicsLayout | traversal.Traversal | StrainMap]:
    """Encode frames, resolved quadrature and body offsets once per binding.

    Args:
        model: One homogeneous build.
        world_ids: Its global world indices.
        name: Bound operation.
        target: Optional frame and sample grid.
        frame_rows: Original rows of per-world physical mounts.

    Returns:
        Output description and packed site rows in group order.
    """
    num_worlds = len(world_ids)
    if name in mech.KINEMATICS:
        if target is None:
            raise TypeError("Supply a target Frame")
        if name == "strain":
            samples = strain_map(model, target, num_worlds)
            shape = mech.output_shape(
                name,
                num_worlds,
                model.num_generalized_velocities,
                samples.basis.shape[1:-2],
            )
            fields = (
                (model, samples.link.spec, "length"),
                (model, samples.link.spec, "reference_strain"),
            )
            return Layout(model, world_ids, shape, fields), samples
        motion_traversal = traversal.kinematics(
            model, num_worlds, target, frame_rows, share_metric=True
        ).compact()
        description: traversal.Traversal | offsets.DynamicsLayout = motion_traversal
    else:
        if target is not None:
            raise TypeError("Unexpected frame for a dynamics query")
        description = offsets.build_dynamics_layout(
            model,
            num_worlds,
            frame_rows=frame_rows,
            sample_polynomials=True,
            include_closures=name == "forward_dynamics",
        )
        motion_traversal = description.motion_traversal
    shape = mech.output_shape(
        name,
        num_worlds,
        model.num_generalized_velocities,
        motion_traversal.sample_shape,
    )
    return Layout(model, world_ids, shape, motion_traversal.fields), description


def _descriptions(
    runtime: ModelRuntime, name: str, target: Any, skip: tuple[sm.Model, ...] = ()
) -> list[tuple[Layout, offsets.DynamicsLayout | traversal.Traversal | StrainMap]]:
    """Resolve the device contract for all groups before launching.

    Args:
        runtime: Warp runtime owning all groups.
        name: Mechanical query.
        target: Frame, model to frame mapping or None.
        skip: Model groups already backed by compatible runtime storage.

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
        _describe(
            m,
            world_ids,
            name,
            target[m] if isinstance(target, dict) else target,
            runtime._frame_rows.get(m),
        )
        for m, world_ids in runtime.groups.items()
        if m not in skip
    ]


def layouts(
    runtime: ModelRuntime, name: str, *, target: Any = None
) -> tuple[Layout, ...]:
    """Resolve dimensions before allocating device memory.

    Args:
        runtime: Prepared Warp runtime.
        name: Query name.
        target: Frame for a pose, Jacobian or strain sample.

    Returns:
        One descriptor per distinct build.
    """
    return tuple(desc for desc, _ in _descriptions(runtime, name, target))


def allocate_output(runtime: ModelRuntime, name: str, *, target: Any = None) -> Any:
    """Allocate outputs in the runtime precision.

    Args:
        runtime: Prepared Warp runtime.
        name: Query name.
        target: Frame for a pose, Jacobian or strain sample.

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


def runtime_workspace(runtime: ModelRuntime, name: str) -> Workspace:
    """Reuse group buffers for sequential queries and bound steps on one stream.

    Args:
        runtime: Runtime owning the current model group layouts.
        name: Mechanical operation without a frame target.

    Returns:
        Workspace with fresh diagnostics and reusable per-model scratch.
    """
    stream = current_stream(runtime.device)
    cache = runtime._workspaces
    if not hasattr(cache, "groups"):
        cache.groups = {}
    previous, groups = cache.groups.get(name, (None, {}))
    workspace = _allocate_workspace(
        runtime, name, _reuse=groups if previous == stream else None
    )
    cache.groups[name] = (stream, workspace.groups)
    return workspace


def allocate_workspace(
    runtime: ModelRuntime,
    name: str,
    *,
    target: Any = None,
    fused: bool = False,
) -> Workspace:
    """Allocate double precision assembly scratch on the runtime device.

    Args:
        runtime: Prepared Warp runtime.
        name: Query name.
        target: Frame for a pose, Jacobian or strain sample.
        fused: Force a single dense forward kernel to reduce CUDA scratch.

    Returns:
        Reusable workspace with independent group buffers.
    """
    return _allocate_workspace(runtime, name, target=target, fused=fused)


def allocate_step_workspace(integrator: FixedStepIntegrator) -> Workspace:
    """Bind the mechanics equation selected by an integration method.

    Args:
        integrator: Bound method and step duration.

    Returns:
        Private implicit scratch or the ordinary forward dynamics workspace.
    """
    if integrator.uses_implicit_passive_forces:
        return _allocate_workspace(
            integrator.runtime, "forward_dynamics", implicit_integrator=integrator
        )
    return runtime_workspace(integrator.runtime, "forward_dynamics")


def _closure_frames(
    description: offsets.DynamicsLayout,
    schedule: BlockSchedule | None,
    device: Any,
) -> dict[sm.Frame, tuple[int, wp.array | None]]:
    """Locate each frame's already composed pose and velocity columns.

    Args:
        description: Motion nodes and closure targets for this group.
        schedule: Recursive factorization, or None for full Jacobians.
        device: Device owning the motion buffers.

    Returns:
        Frame nodes and optional maps from model columns to compact storage.
    """
    if not description.closure_nodes or schedule is None:
        return {
            frame: (node, None) for frame, node in description.closure_nodes.items()
        }
    motion = description.motion_traversal
    ranges = motion.velocity_ranges()
    shifts = {node: shift for node, _, shift, _ in schedule.prefixes}
    result = {}
    for frame, target in description.closure_nodes.items():
        # An anchor on the fixed side of a moving root need not share the
        # removed translation. Evaluate these rare frames on their own path.
        missing = set(motion.root_translations)
        columns = np.full((len(motion.strain_basis.components), 2), -1, np.int32)
        node = target
        # The last increment of a block contains the prefix sum of its
        # columns. Earlier increments must not contribute a second time.
        while node:
            missing.discard(node)
            start, stop = ranges[node]
            for index in range(start, stop):
                if columns[index, 0] < 0:
                    columns[index] = node, index - start + shifts.get(node, 0)
            node = int(motion.steps[node, traversal.PARENT])
        if not missing:
            result[frame] = target, wp.array(columns, dtype=int, device=device)
    return result


def _allocate_site_cache(
    num_entries: int, num_worlds: int, dtype: Any, device: Any, *, zero: bool = False
) -> wp.array:
    """Store consecutive samples together on CPU and consecutive worlds on CUDA.

    Args:
        num_entries: Number of sites or independent correction entries.
        num_worlds: Worlds in the group.
        dtype: Warp element type.
        device: Execution device.
        zero: Initialize readiness flags to zero.

    Returns:
        A view indexed by entry and world on both devices.
    """
    allocate = wp.zeros if zero else wp.empty
    if device.is_cpu:
        return allocate(
            (num_worlds, num_entries), dtype=dtype, device=device
        ).transpose()
    return allocate((num_entries, num_worlds), dtype=dtype, device=device)


def _property_ranges(dynamics_layout: offsets.DynamicsLayout) -> np.ndarray:
    """Identify the physical fields read by each kind of cached property.

    Args:
        dynamics_layout: Packed site and traversal layout in physical field order.

    Returns:
        Start, exclusive end and property kind for contiguous dependent fields.
        Only rigid aggregates depend on the reference strain.
    """
    sites = dynamics_layout.mass_sites
    width = dynamics_layout.motion_traversal.width
    dependencies = np.zeros(width, dtype=np.int32)
    rigid = np.zeros(len(sites), dtype=bool)
    for start, end in dynamics_layout.site_layout.rigid_site_ranges:
        rigid[start:end] = True
    starts, first = np.unique(sites[:, offsets.FIELD].astype(int), return_index=True)
    for site, start, end in zip(first, starts, [*starts[1:], width], strict=True):
        if sites[site, offsets.SHAPE] == offsets.BODY:
            dependencies[start:end] = ATTACHED_BODY
            continue
        kind = RIGID_AGGREGATE if rigid[site] else MATERIAL_SECTION
        dependencies[start:end] = kind
        length = int(sites[site, offsets.LENGTH])
        # Length precedes the six reference strain components.
        dependencies[length : length + (7 if rigid[site] else 1)] = kind
    boundaries = np.r_[0, np.flatnonzero(np.diff(dependencies)) + 1, width]
    return np.asarray(
        [
            (a, b, dependencies[a])
            for a, b in zip(boundaries[:-1], boundaries[1:], strict=True)
            if dependencies[a]
        ],
        dtype=np.int32,
    ).reshape(-1, 3)


def _allocate_material_corrections(
    dynamics_workspace: DynamicsWorkspace,
    site_stiffness_ranges: np.ndarray,
    num_dofs: int,
    num_worlds: int,
    device: Any,
) -> None:
    """Pack the active lower triangles of a fixed step's material correction.

    Args:
        dynamics_workspace: CUDA workspace belonging to one implicit integrator.
        site_stiffness_ranges: Coordinate bounds and source offset of each mass site.
        num_dofs: Generalized velocity width.
        num_worlds: Number of worlds in this layout.
        device: CUDA device used for projection.

    Returns:
        None. Joint rows and cross-block pairs require no cache entries.
    """
    first_columns = np.arange(1, num_dofs + 1, dtype=np.int32)
    sources: list[list[int]] = [[] for _ in range(num_dofs)]
    for site, (first, stop, _) in enumerate(site_stiffness_ranges):
        for row in range(first, stop):
            sources[row].append(site)
        if stop > first:
            first_columns[first:stop] = np.minimum(first_columns[first:stop], first)
    widths = np.arange(1, num_dofs + 1) - first_columns
    offsets = np.cumsum(widths) - widths
    ends = np.cumsum([len(row) for row in sources])
    dynamics_workspace.material_correction_rows = wp.array(
        np.column_stack(
            (first_columns, offsets, np.r_[0, ends[:-1]][:num_dofs], ends)
        ).astype(np.int32),
        dtype=wp.vec4i,
        device=device,
    )
    dynamics_workspace.material_correction_sites = wp.array(
        [site for row in sources for site in row], dtype=int, device=device
    )
    dynamics_workspace.material_inertia_corrections = wp.empty(
        (int(widths.sum()), num_worlds), dtype=wp.float64, device=device
    )
    dynamics_workspace.refresh_material_corrections = wp.empty(
        num_worlds, dtype=int, device=device
    )


def _allocate_workspace(
    runtime: ModelRuntime,
    name: str,
    *,
    target: Any = None,
    fused: bool = False,
    implicit_integrator: FixedStepIntegrator | None = None,
    _reuse: dict | None = None,
    only_model: sm.Model | None = None,
) -> Workspace:
    """Allocate double precision assembly scratch on the runtime device.

    Args:
        runtime: Prepared Warp runtime.
        name: Query name.
        target: Frame for a pose, Jacobian or strain sample.
        fused: Force a single dense forward kernel to reduce CUDA scratch.
        implicit_integrator: Bound step that owns the effective dynamics equation.
        _reuse: Internal runtime scratch transferred across a model replacement.
        only_model: Restrict a private frame query to one model group.

    Returns:
        Reusable workspace with independent group buffers.
    """
    if fused and (
        name != "forward_dynamics" or runtime.forward_dynamics_solver != "dense"
    ):
        raise ValueError("fused=True requires dense forward dynamics")
    device = runtime.device
    groups: dict[sm.Model, _MechanicsBuffers | _StrainBuffers] = {}
    groups.update(_reuse or {})
    skip = tuple(
        m
        for m in runtime.groups
        if m in groups or (only_model is not None and m is not only_model)
    )
    for layout, description in _descriptions(runtime, name, target, skip):
        model = layout.model
        num_dofs = model.num_generalized_velocities
        num_worlds = len(layout.world_ids)
        world_ids = wp.array(layout.world_ids, dtype=wp.int32, device=device)
        status_codes = wp.empty(num_worlds, dtype=wp.int32, device=device)
        if isinstance(description, StrainMap):
            basis = description.basis
            weights = basis.reshape(
                basis.shape[0], prod(basis.shape[1:-1]), basis.shape[-1]
            )
            groups[model] = _StrainBuffers(
                layout,
                description.link,
                wp.array(weights, dtype=wp.float64, device=device),
                world_ids,
                status_codes,
            )
            continue
        recursive_forward = (
            name == "forward_dynamics"
            and runtime.forward_dynamics_solver == "recursive"
        )
        recursive = name in EFFORT_QUERIES or recursive_forward
        factors = None
        cuda_recursive_stages = None
        cuda_dense_stages = None
        project_sites = False
        width = num_dofs
        impedance_decomposition = (
            implicit_integrator._impedance_decomposition(model)
            if implicit_integrator
            else None
        )
        dynamics_workspace = None
        use_planar_storage = False
        if isinstance(description, offsets.DynamicsLayout):
            use_planar_storage = (
                description.supports_planar_inertia
                and not description.closure_nodes
                and (not recursive or recursive_forward)
            )
            if name == "forward_dynamics" and implicit_integrator is None:
                description.validate_inertia_rank(num_dofs)
            motion_traversal = description.motion_traversal
            dynamics_workspace = DynamicsWorkspace()
            dynamics_workspace.elastic_energy_offset = description.elastic_energy_offset
            dynamics_workspace.dt = wp.float64(
                implicit_integrator.dt if implicit_integrator else 0.0
            )
            dynamics_workspace.compute_stiffness = name == "stiffness_matrix"
            dynamics_workspace.compute_damping = name == "damping_matrix"
            dynamics_workspace.damping_force_only = name == "damping_force"
            dynamics_workspace.elastic_only = name in (
                "elastic_force",
                "elastic_energy",
                "potential_energy",
                "total_energy",
                "static_residual",
            )
            dynamics_workspace.mass_sites = wp.array(
                description.mass_sites, dtype=wp.float64, device=device
            )
            dynamics_workspace.scalar_joint_offsets = wp.array(
                description.scalar_joint_offsets, dtype=wp.int32, device=device
            )
            impedance = (
                description.coordinate_impedance
                if impedance_decomposition is None
                else impedance_decomposition.local_coordinate_impedance
            )
            if len(impedance.pairs):
                dynamics_workspace.impedance_entries = wp.array(
                    impedance.pairs, dtype=wp.vec2i, device=device
                )
                dynamics_workspace.impedance_coefficients = wp.array(
                    impedance.coefficients, dtype=wp.vec2d, device=device
                )
                dynamics_workspace.impedance_preload = wp.array(
                    impedance.preload, dtype=wp.float64, device=device
                )
            dynamics_workspace.recursive = recursive
            dynamics_workspace.supports_planar_inertia = (
                description.supports_planar_inertia
            )
            dynamics_workspace.planar_link_offsets = wp.array(
                np.asarray(description.planar_link_offsets, np.int32),
                dtype=int,
                device=device,
            )
            rigid_group_sizes = np.zeros(len(motion_traversal.targets), dtype=np.int32)
            for first, stop in description.site_layout.rigid_site_ranges:
                rigid_group_sizes[first] = stop - first
                rigid_group_sizes[first + 1 : stop] = -1
            dynamics_workspace.rigid_group_sizes = wp.array(
                rigid_group_sizes, dtype=int, device=device
            )
            material_sites = description.site_layout.material_site_indices
            if len(material_sites):
                num_sites = len(description.mass_sites)
                dynamics_workspace.sections = _allocate_site_cache(
                    num_sites, num_worlds, SectionProperties, device
                )
                dynamics_workspace.section_ready = _allocate_site_cache(
                    num_sites, num_worlds, int, device, zero=True
                )
            if description.site_layout.rigid_site_ranges or len(material_sites):
                dynamics_workspace.property_ranges = wp.array(
                    _property_ranges(description), dtype=wp.vec3i, device=device
                )
                dynamics_workspace.cached_physical_params = wp.empty(
                    (num_worlds, motion_traversal.width),
                    dtype=wp.float64,
                    device=device,
                )
                dynamics_workspace.has_cached_params = wp.zeros(
                    num_worlds, dtype=int, device=device
                )
            if recursive or description.site_layout.rigid_site_ranges:
                dynamics_workspace.masses = wp.empty(
                    (num_worlds, len(motion_traversal.targets)),
                    dtype=MassProperties,
                    device=device,
                )
            terms_width = num_dofs * num_dofs + 3 * num_dofs
            if (
                device.is_cuda
                and name
                in (
                    "forward_dynamics",
                    "dynamics_terms",
                    "inertia_matrix",
                    "coriolis_force",
                    "gravity_force",
                )
                and not recursive
                and not fused
                and isinstance(description, offsets.DynamicsLayout)
                and use_cuda_projection(num_dofs, motion_traversal)
            ):
                cache = runtime._workspaces
                stream = current_stream(device)
                if getattr(cache, "site_stream", None) != stream:
                    cache.site_tables = {}
                    cache.site_stream = stream
                cuda_dense_stages = allocate_cuda_dense_stages(
                    num_worlds,
                    num_dofs,
                    description.mass_traversal,
                    device,
                    cache.site_tables,
                    name,
                    use_planar_storage=use_planar_storage,
                    direct_layout=len(runtime.groups) == 1
                    and not description.site_layout.rigid_site_ranges,
                )
                dynamics_workspace.inertia_only = name == "inertia_matrix"
                dynamics_workspace.force_only = name in (
                    "gravity_force",
                    "coriolis_force",
                )
                dynamics_workspace.gravity_only = name == "gravity_force"
                terms_width = cuda_dense_stages.term_count
            if recursive_forward:
                terms_width = 2 * num_dofs
                project_sites = device.is_cuda and use_cuda_projection(
                    num_dofs, motion_traversal
                )
                block_schedule = elimination_schedule(
                    description.mass_traversal if project_sites else motion_traversal,
                    description.coordinate_impedance.coupled_joint_blocks
                    if implicit_integrator is not None
                    else (),
                )
                width = block_schedule.width
                if implicit_integrator is not None:
                    dynamics_workspace.max_block_dofs = width
                    terms_width += num_dofs * width
                # A rigid serial chain has neither independent strain samples
                # nor sibling blocks. Its fused traversal needs no branch barriers.
                if (
                    device.is_cuda
                    and num_dofs
                    and (
                        project_sites
                        or not np.array_equal(
                            block_schedule.blocks[:, 2],
                            np.arange(len(block_schedule.blocks)) - 1,
                        )
                    )
                ):
                    cuda_recursive_stages = allocate_cuda_tree_stages(
                        motion_traversal,
                        block_schedule,
                        rigid_group_sizes,
                        description.site_layout.active_site_indices
                        if project_sites
                        else None,
                        material_sites,
                        num_worlds,
                        device,
                        use_planar_storage=use_planar_storage,
                    )
                factors = allocate_recursive_factors(
                    block_schedule,
                    num_worlds,
                    num_dofs,
                    device,
                    use_planar_storage=use_planar_storage,
                )
            elif recursive:
                terms_width = 4 * num_dofs
                ranges = motion_traversal.velocity_ranges()
                width = int(np.max(ranges[:, 1] - ranges[:, 0]))
                dynamics_workspace.accelerations = wp.empty(
                    (num_worlds, len(motion_traversal.steps)),
                    dtype=Vec6d,
                    device=device,
                )
                dynamics_workspace.reactions = wp.empty_like(
                    dynamics_workspace.accelerations
                )
            dynamics_workspace.terms = wp.empty(  # type: ignore[assignment]
                (num_worlds, terms_width),
                dtype=wp.float64,
                device=device,
            )
        else:
            motion_traversal = description
            width = len(motion_traversal.strain_basis.components)
        motion_workspace = allocate_motion_workspace(
            motion_traversal,
            num_worlds,
            width,
            device,
            name != "forward_kinematics",
            recursive=recursive,
            use_planar_storage=use_planar_storage,
            restore_origin=recursive_forward and bool(description.closure_nodes),
        )
        if (
            isinstance(description, offsets.DynamicsLayout)
            and not recursive
            and cuda_dense_stages is None
        ):
            active_dof_ranges, active_velocity_dofs = (
                traversal.active_velocity_dofs_by_node(motion_traversal)
            )
            motion_workspace.active_dof_ranges = wp.array(
                active_dof_ranges, dtype=wp.vec2i, device=device
            )
            motion_workspace.active_velocity_dofs = wp.array(
                active_velocity_dofs, dtype=int, device=device
            )
        size = motion_traversal.width
        num_active_dofs = len(motion_traversal.strain_basis.components)
        width = (
            num_dofs * num_dofs + 3 * num_dofs
            if isinstance(layout.shape, DynamicsTerms)
            else prod(layout.shape[1:])
        )
        direct = (
            name in DERIVED_MATRICES or name in FORCE_COMPONENTS or name in ENERGIES
        )
        if (
            project_sites or cuda_dense_stages is not None
        ) and description.site_layout.rigid_site_ranges:
            dynamics_workspace.active_site_indices = wp.array(
                description.site_layout.active_site_indices, dtype=int, device=device
            )
        if project_sites or implicit_integrator is not None:
            # One compact triangle per deformable site. Rigid attachments
            # can target a deformable node but add no stiffness.
            ranges = np.zeros((len(motion_traversal.targets), 3), dtype=np.int32)
            entry_count = 0
            for site in description.site_layout.material_site_indices:
                node = motion_traversal.targets[site]
                first = int(motion_traversal.steps[node, traversal.START])
                stop = int(motion_traversal.steps[node, traversal.STOP])
                ranges[site] = first, stop, entry_count
                site_width = stop - first
                entry_count += site_width * (site_width + 1) // 2
            if project_sites or cuda_dense_stages is not None:
                dynamics_workspace.site_stiffness_ranges = wp.array(
                    ranges, dtype=wp.vec3i, device=device
                )
            if implicit_integrator is not None:
                if entry_count and (project_sites or cuda_dense_stages is not None):
                    _allocate_material_corrections(
                        dynamics_workspace, ranges, num_dofs, num_worlds, device
                    )
                dynamics_workspace.stiffness_offsets = wp.array(
                    ranges[:, 2].copy(), dtype=int, device=device
                )
                dynamics_workspace.site_inertia_corrections = _allocate_site_cache(
                    entry_count, num_worlds, wp.float64, device
                )
        if (
            cuda_dense_stages is not None
            and not cuda_dense_stages.fuse_planar_motion_and_projection
        ):
            internal, terminal = motion_traversal.partition_motion_nodes()
            if len(terminal):
                motion_workspace.internal_nodes = wp.array(
                    internal, dtype=int, device=device
                )
                motion_workspace.terminal_nodes = wp.array(
                    terminal, dtype=int, device=device
                )
        cuda_frame_valid = None
        if (
            device.is_cuda
            and only_model is not None
            and name == "jacobian"
            and use_cuda_projection(num_active_dofs, motion_traversal)
        ):
            # A frame path accumulates into one set of columns. A traversal
            # with side branches must keep separate columns for each node.
            steps = motion_traversal.steps
            if (
                len(motion_traversal.targets) == 1
                and motion_traversal.targets[0] == len(steps) - 1
                and np.array_equal(
                    steps[1:, traversal.PARENT], np.arange(len(steps) - 1)
                )
            ):
                cuda_frame_valid = wp.empty(
                    (len(steps) - 1, num_worlds), dtype=int, device=device
                )
        if (
            cuda_dense_stages is not None
            or cuda_recursive_stages is not None
            or cuda_frame_valid is not None
        ):
            steps = motion_traversal.steps
            nodes = np.flatnonzero(
                (steps[:, traversal.IS_VARIABLE_STRAIN] > 0)
                & (steps[:, traversal.STOP] > steps[:, traversal.START])
                & (steps[:, traversal.KIND] == traversal.BACKBONE)
            )
            if len(nodes):
                slots = np.full(len(steps), -1, dtype=np.int32)
                slots[nodes] = np.arange(len(nodes))
                tasks = [
                    (node, j, slots[node])
                    for node in nodes
                    for j in range(
                        int(steps[node, traversal.START]),
                        int(steps[node, traversal.STOP]),
                    )
                ]
                motion_workspace.strain_slots = wp.array(
                    slots, dtype=int, device=device
                )
                motion_workspace.strain_columns = wp.array(
                    np.asarray(tasks, dtype=np.int32), dtype=wp.vec3i, device=device
                )
                motion_workspace.strain_increments = wp.empty(
                    (len(nodes), num_worlds), dtype=StrainIncrement, device=device
                )
        # Compact frames pack only q and v. The full layout also writes a
        # generalized input for every velocity, even when that input is zero.
        input_width = num_dofs if num_active_dofs == num_dofs else 0
        groups[model] = _MechanicsBuffers(
            layout,
            bind_fields(runtime, layout.fields),
            size,
            world_ids,
            motion_workspace,
            dynamics_workspace,
            wp.empty(
                (
                    num_worlds,
                    size
                    + 2 * num_active_dofs
                    + input_width
                    + model.num_generalized_coordinates
                    - num_dofs,
                ),
                dtype=wp.float64,
                device=device,
            ),
            None
            if direct
            else dynamics_workspace.terms
            if name != "forward_dynamics" and cuda_dense_stages is not None
            else wp.empty((num_worlds, width), dtype=wp.float64, device=device),
            status_codes,
            factors,
            cuda_dense_stages,
            cuda_recursive_stages,
            allocate_impedance_workspace(
                impedance_decomposition,
                num_worlds,
                factors.elimination_blocks.shape[0],
                device,
                use_planar_storage=use_planar_storage,
            )
            if impedance_decomposition is not None
            else None,
            None
            if motion_traversal.dof_indices is None
            else wp.array(motion_traversal.dof_indices, dtype=wp.int32, device=device),
            metric_grid_start=motion_traversal.metric_grid_start,
            closure_frames=_closure_frames(
                description, block_schedule if recursive_forward else None, device
            )
            if name == "forward_dynamics"
            else {},
            cuda_frame_valid=cuda_frame_valid,
            coupled_blocks=bool(
                recursive_forward
                and implicit_integrator is not None
                and description.coordinate_impedance.coupled_joint_blocks
            ),
        )
        if len(runtime.groups) == 1 and (
            cuda_dense_stages is not None or cuda_recursive_stages is not None
        ):
            groups[model] = replace(
                groups[model], cuda_strain=bind_strain_evaluation(groups[model])
            )
    return Workspace(
        runtime,
        name,
        dict(target) if isinstance(target, dict) else target,
        {m: groups[m] for m in runtime.groups if m in groups},
        wp.empty(runtime.num_worlds, dtype=wp.int32, device=device),
        (
            bind_cuda_trees(
                [
                    g
                    for g in groups.values()
                    if isinstance(g, _MechanicsBuffers)
                    and g.cuda_recursive_stages is not None
                ]
            )
            if name == "forward_dynamics"
            and runtime.forward_dynamics_solver == "recursive"
            else bind_cuda_assembly(
                [
                    groups[m]
                    for m in runtime.groups
                    if m in groups
                    and isinstance(groups[m], _MechanicsBuffers)
                    and groups[m].cuda_dense_stages is not None
                ],
                name == "forward_dynamics",
                runtime.dtype if name == "dynamics_terms" else None,
            )
        )
        if device.is_cuda
        else None,
        ref(implicit_integrator) if implicit_integrator is not None else None,
    )


def allocate_motion_workspace(
    motion_traversal: traversal.Traversal,
    num_worlds: int,
    num_dofs: int,
    device: Any,
    compute_columns: bool,
    *,
    recursive: bool = False,
    restore_origin: bool = False,
    use_planar_storage: bool = False,
) -> MotionWorkspace:
    """Upload static descriptors and preallocate reusable spatial buffers.

    Args:
        motion_traversal: Resolved mechanical path.
        num_worlds: Local world count.
        num_dofs: Active velocity width.
        device: Warp device.
        compute_columns: Allocate velocity columns.
        recursive: Express spatial quantities about the root in world axes.
        restore_origin: Save removed displacements for shared closure queries.
        use_planar_storage: Pack xy motion in the private mass traversal.

    Returns:
        Device arrays shared across evaluations.
    """
    motion_workspace = MotionWorkspace()
    motion_workspace.recursive = recursive
    steps = motion_traversal.steps
    if recursive:
        # Use the same common translations as JAX. In particular, a slide
        # after a revolute motion in a compound joint must keep its lever arm.
        for node in motion_traversal.root_translations:
            if steps[node, traversal.KIND] == traversal.FIXED:
                steps = steps.copy()
                transform = steps[
                    node, traversal.POSE : traversal.COEFFICIENT_START
                ].reshape(4, 4)
                origin = transform[:3, 3]
                motion_workspace.mount_position = wp.vec3d(*origin)
                origin[:] = 0
            else:
                motion_workspace.translation_node = int(node)
                if restore_origin:
                    motion_workspace.root_displacements = wp.empty(
                        num_worlds, dtype=wp.vec3d, device=device
                    )
    motion_workspace.steps = wp.array(steps, dtype=wp.float64, device=device)
    motion_workspace.reference_abscissas = wp.array(
        motion_traversal.reference_abscissas, dtype=wp.float64, device=device
    )
    motion_workspace.strain_basis.components = wp.array(
        motion_traversal.strain_basis.components, dtype=wp.int32, device=device
    )
    motion_workspace.strain_basis.coefficients = wp.array(
        motion_traversal.strain_basis.coefficients, dtype=wp.float64, device=device
    )
    motion_workspace.strain_basis.samples = wp.array(
        motion_traversal.strain_basis.samples, dtype=wp.float64, device=device
    )
    motion_workspace.targets = wp.array(
        motion_traversal.targets, dtype=wp.int32, device=device
    )
    shape = (num_worlds, len(motion_traversal.steps))
    columns = (*shape, max(1, num_dofs) if compute_columns else 1)
    if use_planar_storage:
        motion_workspace.planar_poses = wp.empty(
            shape, dtype=PlanarMotion, device=device
        )
    else:
        motion_workspace.poses = wp.empty(shape, dtype=SpatialMotion, device=device)
    if use_planar_storage:
        motion_workspace.planar_columns = wp.empty(
            columns, dtype=wp.vec3d, device=device
        )
    elif device.is_cuda and compute_columns:
        # Consecutive projection threads read the same column in adjacent worlds.
        motion_workspace.motion_columns = wp.empty(
            (columns[1], columns[2], columns[0]), dtype=Vec6d, device=device
        ).transpose((2, 0, 1))
    else:
        motion_workspace.motion_columns = wp.empty(columns, dtype=Vec6d, device=device)
    return motion_workspace
