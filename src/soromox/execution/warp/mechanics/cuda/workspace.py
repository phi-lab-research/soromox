"""CUDA branch schedules and temporary storage for staged mechanics."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import warp as wp

from ....mechanics import traversal
from ....mechanics.blocks import BlockSchedule
from ....mechanics.scheduling import dependency_levels
from ...math.spatial import Mat6, Vec6d
from ..kernels import CudaSiteContributions
from ..kernels.cuda.batches import AssemblyGroup
from ..kernels.cuda.block_elimination import COOPERATIVE, FUSED, EliminationConfig
from ..recursive import (
    BlockSiteContributions,
    PlanarBlockSiteContributions,
)

if TYPE_CHECKING:
    from ..workspace import _MechanicsBuffers


@dataclass(frozen=True)
class CudaDenseStages:
    """Reuse the intermediate results of the dense CUDA solve.

    Args:
        valid: One validity flag per increment and world.
        sites: Mass contributions projected independently for each site.
        term_count: Width of the requested matrix, vector or combined output when flattened.
    """

    valid: wp.array
    """Increment validity in traversal order."""
    sites: CudaSiteContributions
    """Per-site scratch shared by projection, assembly and solve."""
    term_count: int


def use_cuda_projection(num_dofs: int, motion_traversal: traversal.Traversal) -> bool:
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


def allocate_cuda_dense_stages(
    num_worlds: int,
    num_dofs: int,
    motion_traversal: traversal.Traversal,
    device: Any,
    name: str = "forward_dynamics",
) -> CudaDenseStages:
    """Allocate dense projection scratch for active sites only.

    Args:
        num_worlds: Group row count.
        num_dofs: Generalized velocity width.
        motion_traversal: Motion traversal and mass samples.
        device: CUDA device of the runtime.
        name: Mechanical query selecting the required columns.

    Returns:
        Private buffers reused by direct queries and prepared launches.
    """
    num_sites = len(motion_traversal.targets)
    sites = CudaSiteContributions()
    force_only = name in ("coriolis_force", "gravity_force")
    # Adjacent threads handle adjacent worlds at the same site and column.
    # Expose the same (site, world, column) indexing to every consumer.
    if not force_only:
        shape = (num_sites, num_dofs, num_worlds)
        sites.columns = wp.empty(shape, dtype=Vec6d, device=device).transpose((0, 2, 1))
        sites.moments = wp.empty(shape, dtype=wp.vec3d, device=device).transpose(
            (0, 2, 1)
        )
    num_loads = num_dofs if force_only else 3 * num_dofs
    if name == "inertia_matrix":
        num_loads = 0
    sites.loads = wp.empty(
        (num_sites, num_loads + 1, num_worlds), dtype=wp.float64, device=device
    ).transpose((0, 2, 1))
    valid = wp.empty(
        (len(motion_traversal.steps) - 1, num_worlds), dtype=wp.int32, device=device
    )
    count = num_loads if force_only else num_dofs**2 + num_loads
    return CudaDenseStages(valid, sites, count)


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
class CudaRecursiveStages:
    """Own a recursive solve's CUDA schedule and diagnostics.

    Attributes:
        motion: Parent-relative motion branches including the identity root.
        blocks: Coordinate branches for inward and outward substitution.
        prefixes: Map from motion node to the local prefix record.
        fixed_sites: Mass sites processed during initialization.
        valid: Increment validity per world.
        block_status_codes: Block diagnostics per world.
        elimination_config: CUDA launch and storage settings for branch elimination.
        projected_sites: Per-site scratch for the inward pass, empty for rigid trees.
    """

    motion: _CudaBranchSchedule
    blocks: _CudaBranchSchedule
    prefixes: wp.array
    fixed_sites: wp.array
    valid: wp.array
    block_status_codes: wp.array
    elimination_config: EliminationConfig
    projected_sites: BlockSiteContributions | PlanarBlockSiteContributions


def _allocate_cuda_block_sites(
    block_schedule: BlockSchedule,
    elimination_config: EliminationConfig,
    num_sites: int,
    num_worlds: int,
    device: Any,
) -> BlockSiteContributions | PlanarBlockSiteContributions:
    """Pack site projection scratch by the width of the owning block.

    Args:
        block_schedule: Coordinate blocks and their ordered sources.
        elimination_config: Kernel configuration defining the shared memory capacity.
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
        scratch_size += elimination_config.scratch_size(width)
        for node, site, _ in block_schedule.sources[begin:end]:
            if site >= 0:
                ranges[site] = node, width, columns, entries
                if parent >= 0:
                    boundary_offsets[site] = boundary_sites, boundary_columns
                    boundary_sites += 1
                    boundary_columns += width
                columns += width
                entries += width * (width + 1) // 2
    is_planar = elimination_config.is_planar
    sites = PlanarBlockSiteContributions() if is_planar else BlockSiteContributions()
    vector = wp.vec3d if is_planar else Vec6d
    sites.ranges = wp.array(ranges, dtype=wp.vec4i, device=device)
    sites.boundary_offsets = wp.array(boundary_offsets, dtype=wp.vec2i, device=device)
    sites.inertia = wp.empty(
        (boundary_sites, num_worlds),
        dtype=wp.mat33d if is_planar else Mat6,
        device=device,
    )
    sites.wrench = wp.empty((boundary_sites, num_worlds), dtype=vector, device=device)
    sites.momentum = wp.empty(
        (boundary_columns, num_worlds), dtype=vector, device=device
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


def allocate_cuda_tree_stages(
    motion_traversal: traversal.Traversal,
    block_schedule: BlockSchedule,
    rigid_sizes: np.ndarray,
    active_sites: np.ndarray | None,
    num_worlds: int,
    device: Any,
) -> CudaRecursiveStages:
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
    elimination_config = FUSED
    if active_sites is not None:
        elimination_config = next(
            (
                candidate
                for candidate in COOPERATIVE
                if block_schedule.width <= candidate.shared_width
            ),
            COOPERATIVE[-1],
        )
    if motion_traversal.is_planar:
        elimination_config = replace(elimination_config, is_planar=True)
    return CudaRecursiveStages(
        motion,
        _build_cuda_branch_schedule(block_schedule.blocks[:, 2], device),
        wp.array(prefixes, dtype=int, device=device),
        wp.array(fixed_sites.astype(np.int32), dtype=int, device=device),
        wp.empty((len(parents) - 1, num_worlds), dtype=int, device=device),
        wp.empty((len(block_schedule.blocks), num_worlds), dtype=int, device=device),
        elimination_config,
        _allocate_cuda_block_sites(
            block_schedule, elimination_config, len(active_sites), num_worlds, device
        )
        if active_sites is not None
        else (
            PlanarBlockSiteContributions()
            if motion_traversal.is_planar
            else BlockSiteContributions()
        ),
    )


@dataclass(frozen=True)
class CudaAssemblyBatch:
    """Device descriptors and exact launch sizes for mixed layouts.

    Attributes:
        groups: Pointers into the workspace's stable group buffers.
        site_ends: Inclusive ends of the projection ranges.
        term_ends: Inclusive ends of the reduction ranges.
        num_sites: Total number of site and world pairs.
        num_terms: Total requested entries over all worlds.
    """

    groups: wp.array
    site_ends: wp.array
    term_ends: wp.array
    num_sites: int
    num_terms: int


def bind_cuda_assembly(groups: list[_MechanicsBuffers]) -> CudaAssemblyBatch | None:
    """Bind mixed CUDA layouts once, before capture or replay.

    Args:
        groups: Dense CUDA groups in runtime order.

    Returns:
        Packed ranges or None for independent execution of a single layout.
    """
    if len(groups) < 2:
        return None
    device = groups[0].packed_params.device
    descriptors = []
    sites = [0]
    terms = [0]
    for group in groups:
        model = group.layout.model
        stages = group.cuda_dense_stages
        assert stages is not None
        row = AssemblyGroup()
        row.operands = group.packed_params
        row.num_dofs = model.num_generalized_velocities
        row.offset = (
            group.config_start
            + model.num_generalized_coordinates
            - model.num_generalized_velocities
        )
        row.motion = group.motion_workspace
        row.dynamics = group.dynamics_workspace
        row.sites = stages.sites
        descriptors.append(row)
        count = len(group.layout.world_ids)
        sites.append(sites[-1] + stages.sites.loads.shape[0] * count)
        terms.append(terms[-1] + stages.term_count * count)
    return CudaAssemblyBatch(
        wp.array(descriptors, dtype=AssemblyGroup, device=device),
        wp.array(np.asarray(sites[1:]) - 1, dtype=int, device=device),
        wp.array(np.asarray(terms[1:]) - 1, dtype=int, device=device),
        sites[-1],
        terms[-1],
    )
