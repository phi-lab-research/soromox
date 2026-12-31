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
from ...mechanics.scheduling import dependency_levels
from ...mechanics.strain import StrainMap, strain_map
from ...queries import UnsupportedQueryError
from ...runtime import ModelRuntime
from ..fields import bind_fields
from ..math.spatial import Mat6, Vec6d
from .assembly import DynamicsWorkspace, MassProperties
from .coordinate_impedance import (
    CoordinateImpedanceWorkspace,
    allocate_impedance_workspace,
)
from .kernels import CudaSiteContributions
from .kernels.block_elimination import COOPERATIVE, FUSED, EliminationConfig
from .kinematics import Motion, MotionWorkspace
from .recursive import (
    BlockSiteContributions,
    RecursiveFactors,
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
class _CudaDenseStages:
    """Reuse the intermediate results of the dense CUDA solve.

    Args:
        valid: One validity flag per increment and world.
        sites: Mass contributions projected independently for each site.
    """

    valid: wp.array
    """Increment validity in traversal order."""
    sites: CudaSiteContributions
    """Per-site scratch shared by projection, assembly and solve."""


def _use_cuda_projection(num_dofs: int, motion_traversal: traversal.Traversal) -> bool:
    """Check if a layout supports projection in parallel CUDA stages.

    Args:
        num_dofs: Number of generalized velocities.
        motion_traversal: Motion increments and mass samples.

    Returns:
        Whether staged projection handles this layout. Batch size and
        workspace size do not affect the decision.
    """
    return bool(
        num_dofs
        and len(motion_traversal.targets)
        and np.any(
            (motion_traversal.steps[:, traversal.KIND] == traversal.BACKBONE)
            & (
                motion_traversal.steps[:, traversal.START]
                < motion_traversal.steps[:, traversal.STOP]
            )
        )
    )


def _allocate_cuda_dense_stages(
    num_worlds: int, num_dofs: int, motion_traversal: traversal.Traversal, device: Any
) -> _CudaDenseStages:
    """Allocate dense projection scratch for active sites only.

    Args:
        num_worlds: Group row count.
        num_dofs: Generalized velocity width.
        motion_traversal: Motion traversal and mass samples.
        device: CUDA device of the runtime.

    Returns:
        Private buffers reused by direct queries and prepared launches.
    """
    shape = (len(motion_traversal.targets), num_worlds)
    sites = CudaSiteContributions()
    sites.columns = wp.empty((*shape, num_dofs), dtype=Vec6d, device=device)
    sites.moments = wp.empty((*shape, num_dofs), dtype=wp.vec3d, device=device)
    sites.loads = wp.empty((*shape, 3 * num_dofs + 1), dtype=wp.float64, device=device)
    valid = wp.empty(
        (len(motion_traversal.steps) - 1, num_worlds), dtype=wp.int32, device=device
    )
    return _CudaDenseStages(valid, sites)


@dataclass(frozen=True)
class _CudaBranchSchedule:
    """Group serial stretches between forks for concurrent execution on CUDA.

    Attributes:
        nodes: Flattened nodes within branches in parent order.
        ranges: Start of each branch and final exclusive end.
        levels: First branch and number of parallel branches per launch.
    """

    nodes: wp.array
    ranges: wp.array
    levels: tuple[tuple[int, int], ...]


def _build_cuda_branch_schedule(
    parents: np.ndarray, device: Any
) -> _CudaBranchSchedule:
    """Pack each unbranched stretch into a single thread's work.

    Args:
        parents: Parent indices in topological order, negative for roots.
        device: CUDA device for the immutable index tables.

    Returns:
        Device tables and launch boundaries at each fork depth.
    """
    children = np.bincount(parents[parents >= 0], minlength=len(parents))
    owners = np.empty(len(parents), np.int32)
    branches: list[list[int]] = []
    incoming = []
    for node, parent in enumerate(parents):
        if parent < 0 or children[parent] != 1:
            incoming.append(-1 if parent < 0 else owners[parent])
            owners[node] = len(branches)
            branches.append([])
        else:
            owners[node] = owners[parent]
        branches[owners[node]].append(node)
    nodes = []
    ranges = [0]
    levels = []
    for level in dependency_levels(np.asarray(incoming)):
        levels.append((len(ranges) - 1, len(level)))
        for index in level:
            nodes.extend(branches[index])
            ranges.append(len(nodes))
    return _CudaBranchSchedule(
        wp.array(nodes, dtype=int, device=device),
        wp.array(ranges, dtype=int, device=device),
        tuple(levels),
    )


@dataclass(frozen=True)
class _CudaRecursiveStages:
    """Own a recursive solve's CUDA schedule and diagnostics.

    Attributes:
        motion: Parent-relative motion branches including the identity root.
        blocks: Coordinate branches for inward and outward substitution.
        prefixes: Map from motion node to the local prefix record.
        fixed_sites: Mass sites processed during initialization.
        valid: Increment validity per world.
        block_status_codes: Block diagnostics per world.
        elimination: CUDA launch and storage settings for branch elimination.
        projected_sites: Per-site scratch for the inward pass, empty for rigid trees.
    """

    motion: _CudaBranchSchedule
    blocks: _CudaBranchSchedule
    prefixes: wp.array
    fixed_sites: wp.array
    valid: wp.array
    block_status_codes: wp.array
    elimination: EliminationConfig
    projected_sites: BlockSiteContributions


def _allocate_cuda_block_sites(
    block_schedule: BlockSchedule,
    elimination: EliminationConfig,
    num_sites: int,
    num_worlds: int,
    device: Any,
) -> BlockSiteContributions:
    """Pack site projection scratch by the width of the owning block.

    Args:
        block_schedule: Coordinate blocks and their ordered sources.
        elimination: Kernel configuration defining the shared memory capacity.
        num_sites: Number of mass sites including fixed attachments.
        num_worlds: Size of this homogeneous group.
        device: CUDA device for the group.

    Returns:
        Private site contributions reused by subsequent evaluations.
    """
    ranges = np.zeros((num_sites, 4), dtype=np.int32)
    boundary_offsets = np.full((num_sites, 2), -1, dtype=np.int32)
    boundary_sites = boundary_columns = 0
    columns = entries = 0
    elimination_offsets = []
    scratch_size = 0
    for first, stop, parent, _, begin, end in block_schedule.blocks:
        width = int(stop - first)
        elimination_offsets.append(scratch_size)
        scratch_size += elimination.scratch_size(width)
        for node, site, _ in block_schedule.sources[begin:end]:
            if site >= 0:
                ranges[site] = node, width, columns, entries
                if parent >= 0:
                    boundary_offsets[site] = boundary_sites, boundary_columns
                    boundary_sites += 1
                    boundary_columns += width
                columns += width
                entries += width * (width + 1) // 2
    sites = BlockSiteContributions()
    sites.ranges = wp.array(ranges, dtype=wp.vec4i, device=device)
    sites.boundary_offsets = wp.array(boundary_offsets, dtype=wp.vec2i, device=device)
    sites.inertia = wp.empty((boundary_sites, num_worlds), dtype=Mat6, device=device)
    sites.wrench = wp.empty((boundary_sites, num_worlds), dtype=Vec6d, device=device)
    sites.momentum = wp.empty(
        (boundary_columns, num_worlds), dtype=Vec6d, device=device
    )
    sites.effort = wp.empty((columns, num_worlds), dtype=wp.float64, device=device)
    sites.passive_force = wp.empty_like(sites.effort)
    sites.inertia_triangle = wp.empty(
        (entries, num_worlds), dtype=wp.float64, device=device
    )
    if scratch_size:
        sites.elimination_offsets = wp.array(
            elimination_offsets, dtype=int, device=device
        )
        sites.elimination_scratch = wp.empty(
            (num_worlds, scratch_size), dtype=wp.float64, device=device
        )
    return sites


def _allocate_cuda_tree_stages(
    motion_traversal: traversal.Traversal,
    block_schedule: BlockSchedule,
    rigid_sizes: np.ndarray,
    active_sites: np.ndarray | None,
    num_worlds: int,
    device: Any,
) -> _CudaRecursiveStages:
    """Prepare independent motion and factor schedules once per layout.

    Args:
        motion_traversal: Motion increments and quadrature targets.
        block_schedule: Recursive block partition.
        rigid_sizes: Rigid group lengths, negative for aggregated members.
        active_sites: Physical rows in projection order or None for serial site assembly.
        num_worlds: Local batch size.
        device: CUDA device selected by the runtime for branch tables and scratch.

    Returns:
        Reusable branch descriptors and per-world scratch.
    """
    parents = motion_traversal.steps[:, traversal.PARENT].astype(np.int32)
    parents[0] = -1
    prefixes = np.full(len(parents), -1, np.int32)
    prefixes[block_schedule.prefixes[:, 0]] = np.arange(len(block_schedule.prefixes))
    owned = np.zeros(len(motion_traversal.targets), dtype=bool)
    sites = block_schedule.sources[:, 1]
    sources = sites[sites >= 0]
    owned[sources if active_sites is None else active_sites[sources]] = True
    fixed_sites = np.flatnonzero((rigid_sizes > 0) | (~owned & (rigid_sizes == 0)))
    motion = _build_cuda_branch_schedule(parents, device)
    # Node zero is initialized separately. A fork at the identity needs no launch.
    if np.count_nonzero(parents == 0) > 1:
        motion = _CudaBranchSchedule(motion.nodes, motion.ranges, motion.levels[1:])
    elimination = FUSED
    if active_sites is not None:
        elimination = next(
            (
                config
                for config in COOPERATIVE
                if block_schedule.width <= config.shared_width
            ),
            COOPERATIVE[-1],
        )
    return _CudaRecursiveStages(
        motion,
        _build_cuda_branch_schedule(block_schedule.blocks[:, 2], device),
        wp.array(prefixes, dtype=int, device=device),
        wp.array(fixed_sites.astype(np.int32), dtype=int, device=device),
        wp.empty((len(parents) - 1, num_worlds), dtype=int, device=device),
        wp.empty((len(block_schedule.blocks), num_worlds), dtype=int, device=device),
        elimination,
        _allocate_cuda_block_sites(
            block_schedule, elimination, len(active_sites), num_worlds, device
        )
        if active_sites is not None
        else BlockSiteContributions(),
    )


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
        closure_frames: Pose nodes and optional recursive column sources by frame.
        cuda_frame_valid: Per-increment validity for a single deformable frame path.
        coupled_blocks: Whether implicit impedance changes the recursive partition.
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
    factors: RecursiveFactors | None
    """Private recursive factors for this model group."""
    cuda_dense_stages: _CudaDenseStages | None
    """Scratch buffers for dense CUDA projection and assembly."""
    cuda_recursive_stages: _CudaRecursiveStages | None
    """Branch schedules and diagnostics for recursive CUDA execution."""
    impedance_workspace: CoordinateImpedanceWorkspace | None
    """Impedance directions and per-world reduced solve scratch."""
    dof_indices: wp.array | None
    """Velocity column map for frame gathering and Jacobian scatter."""
    closure_frames: dict[sm.Frame, tuple[int, wp.array | None]] = field(
        default_factory=dict
    )
    """Pose node and optional (node, slot) map for each closure Jacobian."""
    cuda_frame_valid: wp.array | None = None
    """Flags for parallel frame evaluation on CUDA, indexed by increment and world."""
    coupled_blocks: bool = False
    """Implicit coupling changes the partition used by physical projection."""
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
        return replace(self, dynamics_workspace=descriptor, bound_commands={})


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
        _step: Owner of implicit scratch, absent for ordinary queries.
    """

    runtime: ModelRuntime
    name: str
    target: Any
    groups: dict[sm.Model, _MechanicsBuffers | _StrainBuffers]
    status_codes: wp.array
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
            model, num_worlds, target, frame_rows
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
    stream = wp.get_stream(runtime.device) if runtime.device.is_cuda else None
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
        project_sites = False
        width = num_dofs
        impedance_decomposition = (
            implicit_integrator._impedance_decomposition(model)
            if implicit_integrator
            else None
        )
        dynamics_workspace = None
        if isinstance(description, offsets.DynamicsLayout):
            if name == "forward_dynamics" and implicit_integrator is None:
                description.validate_inertia_rank(num_dofs)
            motion_traversal = description.motion_traversal
            dynamics_workspace = DynamicsWorkspace()
            dynamics_workspace.elastic_energy_offset = description.elastic_energy_offset
            dynamics_workspace.dt = wp.float64(
                implicit_integrator.dt if implicit_integrator else 0.0
            )
            dynamics_workspace.compute_stiffness = name == "stiffness_matrix"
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
            if description.site_layout.rigid_site_ranges:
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
            if recursive_forward:
                terms_width = 2 * num_dofs
                project_sites = device.is_cuda and _use_cuda_projection(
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
                    cuda_recursive_stages = _allocate_cuda_tree_stages(
                        motion_traversal,
                        block_schedule,
                        rigid_group_sizes,
                        description.site_layout.active_site_indices
                        if project_sites
                        else None,
                        num_worlds,
                        device,
                    )
                factors = allocate_recursive_factors(
                    block_schedule, num_worlds, num_dofs, device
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
            restore_origin=recursive_forward and bool(description.closure_nodes),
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
        cuda_dense_stages = None
        if (
            device.is_cuda
            and name == "forward_dynamics"
            and not recursive
            and not fused
            and isinstance(description, offsets.DynamicsLayout)
            and _use_cuda_projection(num_dofs, motion_traversal)
        ):
            cuda_dense_stages = _allocate_cuda_dense_stages(
                num_worlds, num_dofs, description.mass_traversal, device
            )
        if (
            project_sites or cuda_dense_stages is not None
        ) and description.site_layout.rigid_site_ranges:
            dynamics_workspace.active_site_indices = wp.array(
                description.site_layout.active_site_indices, dtype=int, device=device
            )
        if project_sites or (
            cuda_dense_stages is not None and implicit_integrator is not None
        ):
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
            dynamics_workspace.site_stiffness_ranges = wp.array(
                ranges, dtype=wp.vec3i, device=device
            )
            if implicit_integrator is not None:
                dynamics_workspace.site_inertia_corrections = wp.empty(
                    (entry_count, num_worlds), dtype=wp.float64, device=device
                )
        cuda_frame_valid = None
        if (
            device.is_cuda
            and only_model is not None
            and name == "jacobian"
            and _use_cuda_projection(num_active_dofs, motion_traversal)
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
                    + 3 * num_active_dofs
                    + model.num_generalized_coordinates
                    - num_dofs,
                ),
                dtype=wp.float64,
                device=device,
            ),
            None
            if direct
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
            )
            if impedance_decomposition is not None
            else None,
            None
            if motion_traversal.dof_indices is None
            else wp.array(motion_traversal.dof_indices, dtype=wp.int32, device=device),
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
    return Workspace(
        runtime,
        name,
        dict(target) if isinstance(target, dict) else target,
        {m: groups[m] for m in runtime.groups if m in groups},
        wp.empty(runtime.num_worlds, dtype=wp.int32, device=device),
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
    motion_workspace.poses = wp.empty(  # type: ignore[assignment]
        (num_worlds, len(motion_traversal.steps)), dtype=Motion, device=device
    )
    motion_workspace.motion_columns = wp.empty(  # type: ignore[assignment]
        (
            num_worlds,
            len(motion_traversal.steps),
            max(1, num_dofs) if compute_columns else 1,
        ),
        dtype=Vec6d,
        device=device,
    )
    return motion_workspace
