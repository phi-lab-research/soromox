"""CUDA branch schedules and temporary storage for staged mechanics."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import warp as wp

from ....mechanics import traversal
from ....mechanics.blocks import BlockSchedule
from ....mechanics.scheduling import dependency_levels
from ...math.spatial import Mat6, Vec6d
from ...scheduling.cuda.ranges import aligned_thread_count, lanes_per_world
from ..kernels import CudaSiteContributions
from ..kernels.cuda.block_elimination import COOPERATIVE, FUSED, EliminationConfig
from ..recursive import (
    PlanarBlockSiteContributions,
    SpatialBlockSiteContributions,
)


@dataclass(frozen=True)
class CudaDenseStages:
    """Reuse the intermediate results of the dense CUDA solve.

    Args:
        valid: One validity flag per increment and world.
        sites: Mass contributions projected independently for each site.
        term_count: Width of the requested matrix, vector or combined output when flattened.
        num_inertia_tiles: Lower triangle work items per world.
        assembly_size: Number of inertia tiles and load entries per world.
        traversal: Static mass traversal used to bind component ranges.
        fuse_planar_motion_and_projection: Compute each independent leaf motion in its projection thread.
    """

    valid: wp.array
    """Increment validity in traversal order."""
    sites: CudaSiteContributions
    """Per-site scratch shared by projection, assembly and solve."""
    term_count: int
    num_inertia_tiles: int
    assembly_size: int
    traversal: traversal.Traversal
    fuse_planar_motion_and_projection: bool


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
    site_tables: dict[tuple, tuple[wp.array, wp.array]],
    name: str = "forward_dynamics",
    use_planar_storage: bool = False,
    direct_layout: bool = False,
) -> CudaDenseStages:
    """Allocate dense projection scratch for active sites only.

    Args:
        num_worlds: Group row count.
        num_dofs: Generalized velocity width.
        motion_traversal: Motion traversal and mass samples.
        device: CUDA device of the runtime.
        site_tables: Immutable index arrays shared on this runtime stream.
        name: Mechanical query selecting the required columns.
        use_planar_storage: Store angular z and linear xy components at each mass site.
        direct_layout: One layout without packed transfers or aggregated rigid sites.

    Returns:
        Private buffers reused by direct queries and prepared launches.
    """
    num_sites = len(motion_traversal.targets)
    sites = CudaSiteContributions()
    force_only = name in ("coriolis_force", "gravity_force")
    # Adjacent threads handle adjacent worlds at the same site and column.
    # Expose the same (site, world, column) indexing to every consumer.
    if not force_only:
        # Closure queries can add motion nodes. Share only when the ancestry,
        # velocity slices and ordered mass targets all match.
        key = (
            num_dofs,
            motion_traversal.steps[:, traversal.PARENT].tobytes(),
            motion_traversal.velocity_ranges().tobytes(),
            motion_traversal.targets.tobytes(),
        )
        if key not in site_tables:
            ranges, indices = traversal.inertia_site_ranges(
                motion_traversal, num_dofs, tile_width=2
            )
            site_tables[key] = (
                wp.array(ranges, dtype=wp.vec3i, device=device),
                wp.array(indices, dtype=int, device=device),
            )
        sites.site_ranges, sites.site_indices = site_tables[key]
    if use_planar_storage and not force_only:
        sites.planar_columns = wp.empty(
            (num_sites, num_dofs, num_worlds), dtype=wp.vec3d, device=device
        ).transpose((0, 2, 1))
        sites.planar_inertia = wp.empty(
            (num_sites, num_worlds), dtype=wp.float64, device=device
        )
    elif not force_only:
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
    # A site may advance its own motion only if no other site reads or
    # writes that node. Internal nodes require the ordered traversal.
    steps = motion_traversal.steps[1:]
    fuse_planar_motion_and_projection = bool(
        direct_layout
        and use_planar_storage
        and name == "dynamics_terms"
        and np.all(steps[:, traversal.PARENT] == 0)
        and np.all(steps[:, traversal.KIND] == traversal.BACKBONE)
        and not np.any(steps[:, traversal.IS_VARIABLE_STRAIN])
        and np.array_equal(
            np.sort(motion_traversal.targets), np.arange(1, len(steps) + 1)
        )
    )
    # Independent sites report failure through the existing mass field.
    valid = wp.empty(
        (0 if fuse_planar_motion_and_projection else len(steps), num_worlds),
        dtype=wp.int32,
        device=device,
    )
    count = num_loads if force_only else num_dofs**2 + num_loads
    side = (num_dofs + 1) // 2
    tiles = 0 if force_only else side * (side + 1) // 2
    return CudaDenseStages(
        valid,
        sites,
        count,
        tiles,
        tiles + num_loads,
        motion_traversal,
        fuse_planar_motion_and_projection,
    )


@dataclass(frozen=True)
class _CudaBranchSchedule:
    """Group serial stretches between forks for concurrent execution on CUDA.

    Attributes:
        nodes: Flattened nodes in parent order, or None when no branches run.
        ranges: Branch starts and final exclusive end, or None without branches.
        levels: First branch and number of parallel branches per launch.
        max_block_widths: Widest connected block at each depth, empty for motion.
    """

    nodes: wp.array | None
    ranges: wp.array | None
    levels: tuple[tuple[int, int], ...]
    max_block_widths: tuple[int, ...] = ()


def _build_cuda_branch_schedule(
    parents: np.ndarray,
    device: Any,
    *,
    skip: np.ndarray | None = None,
    block_widths: np.ndarray | None = None,
) -> _CudaBranchSchedule:
    """Pack each unbranched stretch into a single thread's work.

    Args:
        parents: Parent indices in topological order, negative for roots.
        device: CUDA device for the immutable index tables.
        skip: Mask of isolated roots handled by the direct solver.
        block_widths: Coordinate counts per block for elimination, or None for motion.

    Returns:
        Device tables and launch boundaries at each fork depth.
    """
    if skip is not None and np.all(skip):
        return _CudaBranchSchedule(None, None, ())
    children = np.bincount(parents[parents >= 0], minlength=len(parents))
    owners = np.empty(len(parents), np.int32)
    branches: list[list[int]] = []
    incoming = []
    for node, parent in enumerate(parents):
        if skip is not None and skip[node]:
            continue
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
    max_block_widths = []
    for level in dependency_levels(np.asarray(incoming)):
        start = len(nodes)
        levels.append((len(ranges) - 1, len(level)))
        for index in level:
            nodes.extend(branches[index])
            ranges.append(len(nodes))
        if block_widths is not None:
            max_block_widths.append(int(block_widths[nodes[start:]].max()))
    return _CudaBranchSchedule(
        wp.array(nodes, dtype=int, device=device),
        wp.array(ranges, dtype=int, device=device),
        tuple(levels),
        tuple(max_block_widths),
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
        independent_entries: Local triangles and loads for blocks without dependencies.
        panels: Block index and cooperative lane count for each direct solve.
        panel_ends: Inclusive thread bounds of each aligned block range.
        panel_threads: Total number of threads including padding.
        elimination_config: CUDA launch and storage settings for branch elimination.
        projected_sites: Per-site scratch for the inward pass, empty for rigid trees.
        traversal: Motion rows used for shared sampled contractions.
        parallel_motion_columns: Propagate independent columns after composing poses.
        has_fixed_transforms: Inherit parent columns at fixed increments in this pass.
    """

    motion: _CudaBranchSchedule
    blocks: _CudaBranchSchedule
    prefixes: wp.array
    fixed_sites: wp.array
    valid: wp.array
    block_status_codes: wp.array
    independent_entries: wp.array | None
    panels: wp.array | None
    panel_ends: wp.array | None
    panel_threads: int
    elimination_config: EliminationConfig
    projected_sites: SpatialBlockSiteContributions | PlanarBlockSiteContributions
    traversal: traversal.Traversal
    parallel_motion_columns: bool
    has_fixed_transforms: bool

    @property
    def sole_independent_block(self) -> bool:
        """Check if the direct solve owns the final world diagnostics.

        Returns:
            True when no sibling status reduction is required.
        """
        return (
            self.independent_entries is not None
            and self.block_status_codes.shape[0] == 1
        )


def _allocate_cuda_block_sites(
    block_schedule: BlockSchedule,
    elimination_config: EliminationConfig,
    is_material_site: np.ndarray,
    independent: np.ndarray,
    num_worlds: int,
    device: Any,
) -> SpatialBlockSiteContributions | PlanarBlockSiteContributions:
    """Pack site projection scratch by the width of the owning block.

    Args:
        block_schedule: Coordinate blocks and their ordered sources.
        elimination_config: Kernel configuration defining the shared memory capacity.
        is_material_site: Whether each active site contributes strain forces.
        independent: Mask of blocks factored without elimination scratch.
        num_worlds: Size of this homogeneous group.
        device: CUDA device for the group.

    Returns:
        Private site contributions reused by subsequent evaluations.
    """
    num_sites = len(is_material_site)
    ranges = np.zeros((num_sites, 4), dtype=np.int32)
    scratch_offsets = np.full((num_sites, 3), -1, dtype=np.int32)
    boundary_sites = material_sites = 0
    parent_columns = 0
    active_columns = []
    columns = entries = 0
    elimination_offsets = []
    scratch_size = 0
    for block, (first, stop, parent, _, begin, end) in enumerate(block_schedule.blocks):
        width = int(stop - first)
        elimination_offsets.append(scratch_size)
        if not independent[block]:
            scratch_size += elimination_config.scratch_size(width)
        for node, site, _ in block_schedule.sources[begin:end]:
            if site >= 0:
                ranges[site] = node, width, columns, entries
                # Scalar blocks project their only column in the site pass.
                # A parent still needs the unprojected inertia and wrench.
                if width > 1 or parent >= 0:
                    scratch_offsets[site, 0] = boundary_sites
                    boundary_sites += 1
                if width > 1:
                    active_columns.extend((site, row) for row in range(width))
                    if is_material_site[site]:
                        scratch_offsets[site, 1] = material_sites
                        material_sites += 1
                if parent >= 0:
                    scratch_offsets[site, 2] = parent_columns
                    parent_columns += width
                columns += width
                entries += width * (width + 1) // 2
    is_planar = elimination_config.is_planar
    sites = (
        PlanarBlockSiteContributions() if is_planar else SpatialBlockSiteContributions()
    )
    vector = wp.vec3d if is_planar else Vec6d
    sites.ranges = wp.array(ranges, dtype=wp.vec4i, device=device)
    sites.active_columns = wp.array(
        np.asarray(active_columns, dtype=np.int32).reshape(-1, 2),
        dtype=wp.vec2i,
        device=device,
    )
    sites.scratch_offsets = wp.array(scratch_offsets, dtype=wp.vec3i, device=device)
    sites.stress = wp.empty((material_sites, num_worlds), dtype=Vec6d, device=device)
    sites.weights = wp.empty(
        (material_sites, num_worlds), dtype=wp.float64, device=device
    )
    sites.inertia = wp.empty(
        (boundary_sites, num_worlds),
        dtype=wp.mat33d if is_planar else Mat6,
        device=device,
    )
    sites.wrench = wp.empty((boundary_sites, num_worlds), dtype=vector, device=device)
    sites.momentum = wp.empty((parent_columns, num_worlds), dtype=vector, device=device)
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
    material_sites: np.ndarray,
    num_worlds: int,
    device: Any,
    *,
    use_planar_storage: bool,
) -> CudaRecursiveStages:
    """Prepare independent motion and factor schedules once per layout.

    Args:
        motion_traversal: Motion increments and quadrature targets.
        block_schedule: Recursive block partition.
        rigid_sizes: Rigid group lengths, negative for aggregated members.
        active_sites: Physical rows in projection order or None for serial site assembly.
        material_sites: Physical indices of material samples.
        num_worlds: Local batch size.
        device: CUDA device selected by the runtime for branch tables and scratch.
        use_planar_storage: Store three motion components per recursive boundary instead of six.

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
    elimination_config = COOPERATIVE if active_sites is not None else FUSED
    if use_planar_storage:
        elimination_config = replace(elimination_config, is_planar=True)
    independent_entries = None
    isolated = block_schedule.independent_blocks if active_sites is not None else None
    panels = panel_ends = None
    panel_threads = 0
    if isolated is not None and np.any(isolated):
        # The first entry of each row is its load. Keep different block
        # widths compact, including sibling branches on a fixed base.
        entries = []
        descriptors = []
        ends = []
        for block in np.flatnonzero(isolated):
            first, stop = block_schedule.blocks[block, :2]
            lanes = lanes_per_world(int(stop - first))
            descriptors.append((block, lanes))
            panel_threads += aligned_thread_count(num_worlds, lanes)
            ends.append(panel_threads - 1)
            row, column = np.tril_indices(stop - first + 1)
            entries.append(
                np.column_stack(
                    (np.full_like(row[1:], block), row[1:] - 1, column[1:] - 1)
                )
            )
        panels = wp.array(descriptors, dtype=wp.vec2i, device=device)
        panel_ends = wp.array(ends, dtype=int, device=device)
        independent_entries = wp.array(
            np.concatenate(entries).astype(np.int32), dtype=wp.vec3i, device=device
        )
    # A fixed transform inherits the parent's column. All other increments
    # must supply the complete local range in the same coordinate order.
    fixed = motion_traversal.steps[1:, traversal.KIND] == traversal.FIXED
    aligned = (
        independent_entries is not None
        and len(block_schedule.blocks) == 1
        and not np.any(block_schedule.prefixes[:, 2])
        and np.all(
            motion_traversal.velocity_ranges()[1:][~fixed] == (0, block_schedule.width)
        )
    )
    has_fixed_transforms = bool(np.any(fixed))
    if aligned:
        motion = _CudaBranchSchedule(None, None, ())
    else:
        motion = _build_cuda_branch_schedule(parents, device)
        # The identity at a fork is initialized before the first branch.
        if np.count_nonzero(parents == 0) > 1:
            motion = replace(motion, levels=motion.levels[1:])
    return CudaRecursiveStages(
        motion,
        _build_cuda_branch_schedule(
            block_schedule.blocks[:, 2],
            device,
            skip=isolated,
            block_widths=block_schedule.blocks[:, 1] - block_schedule.blocks[:, 0],
        ),
        wp.array(prefixes, dtype=int, device=device),
        wp.array(fixed_sites.astype(np.int32), dtype=int, device=device),
        wp.empty((len(parents) - 1, num_worlds), dtype=int, device=device),
        wp.empty((len(block_schedule.blocks), num_worlds), dtype=int, device=device),
        independent_entries,
        panels,
        panel_ends,
        panel_threads,
        elimination_config,
        _allocate_cuda_block_sites(
            block_schedule,
            elimination_config,
            np.isin(active_sites, material_sites),
            block_schedule.independent_blocks,
            num_worlds,
            device,
        )
        if active_sites is not None
        else (
            PlanarBlockSiteContributions()
            if use_planar_storage
            else SpatialBlockSiteContributions()
        ),
        motion_traversal,
        bool(aligned and (has_fixed_transforms or np.any(parents[1:] > 0))),
        has_fixed_transforms,
    )
