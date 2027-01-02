"""Share motion and dependency levels across independent CUDA trees."""

from dataclasses import replace
from functools import cache
from typing import Any

import warp as wp

from ....scheduling.cuda.ranges import locate_work
from ...assembly import DynamicsWorkspace
from ...motion import MotionWorkspace
from ...recursive import (
    PlanarBlockSiteContributions,
    PlanarRecursiveFactors,
    SpatialBlockSiteContributions,
    SpatialRecursiveFactors,
)
from .block_elimination import (
    EliminationConfig,
    make_block_elimination_cuda,
    world_and_lane,
)
from .recursive import (
    PACKED_ELIMINATION_KERNELS,
    compose_branches_cuda,
    finish_tree_cuda,
    initialize_tree_cuda,
    project_block_column_cuda,
    project_block_sites_cuda,
    recover_cuda_branch,
    refresh_block_material_cuda,
)


def _tree_group(factors_type: type, sites_type: type) -> Any:
    """Specialize the descriptor to the dimension of the transmitted wrench.

    Args:
        factors_type: Planar or spatial factors.
        sites_type: Matching projected mass contributions.

    Returns:
        Warp structure for one set of world buffers.
    """

    @wp.struct
    class TreeGroup:
        """Workspace views for one tree layout.

        Attributes:
            component_slots: Packed slot per node and component, or -1 when inactive.
            contractions: Sampled strain values and rates.
            operands: Physical fields, state and applied loads.
            configuration_offset: Configuration offset aligned to velocity indices.
            num_dofs: Velocity width.
            motion: Node motion and columns.
            dynamics: Inertial and passive properties.
            valid: Increment validity.
            fixed_sites: Sites outside deformable blocks.
            parallel_motion_columns: Compose poses when initializing aligned blocks.
            prefixes: Previous interval index for column accumulation.
            nodes: Motion nodes in branch order.
            ranges: Half-open motion ranges.
            blocks: Elimination blocks in branch order.
            block_ranges: Half-open elimination ranges.
            motion_width: Cooperative lanes per branch and world.
            elimination_width: Threads per branch during elimination.
            recovery_width: Warp aligned threads per branch during recovery.
            recovery_groups: Interleaved worlds per CUDA warp.
            sites: Distributed mass projections.
            factors: Local factorizations.
            result: Generalized accelerations.
            block_status: Failure codes per block.
            status: Failure codes per world.
        """

        component_slots: wp.array2d[int]
        contractions: wp.array3d[wp.float64]
        operands: wp.array2d[wp.float64]
        configuration_offset: int
        num_dofs: int
        motion: MotionWorkspace
        dynamics: DynamicsWorkspace
        valid: wp.array2d[int]
        fixed_sites: wp.array[int]
        parallel_motion_columns: bool
        prefixes: wp.array[int]
        nodes: wp.array[int]
        ranges: wp.array[int]
        blocks: wp.array[int]
        block_ranges: wp.array[int]
        motion_width: int
        elimination_width: int
        recovery_width: int
        recovery_groups: int
        sites: sites_type
        factors: factors_type
        result: wp.array2d[wp.float64]
        block_status: wp.array2d[int]
        status: wp.array[int]

    return TreeGroup


SpatialTreeGroup = _tree_group(SpatialRecursiveFactors, SpatialBlockSiteContributions)
PlanarTreeGroup = _tree_group(PlanarRecursiveFactors, PlanarBlockSiteContributions)


@wp.func
def _initialize_trees(thread: int, rows: wp.array[Any], ends: wp.array[int]) -> None:
    """Initialize root motion and physical properties across layouts.

    Args:
        thread: Local thread within this boundary dimension.
        rows: Recursive descriptors for the same boundary dimension.
        ends: Inclusive final thread index per group.

    Returns:
        None. Write to the selected layout's buffers.
    """
    index, local = locate_work(ends, thread)
    row = rows[index]
    initialize_tree_cuda(
        local,
        row.operands,
        row.configuration_offset,
        row.num_dofs,
        row.motion,
        row.dynamics,
        row.valid,
        row.fixed_sites,
        row.parallel_motion_columns,
        row.status,
    )


@wp.kernel(enable_backward=False, module="unique")
def initialize_trees_cuda_kernel(rows: wp.array[Any], ends: wp.array[int]) -> None:
    """Initialize root motion and physical properties across layouts.

    Args:
        rows: Recursive descriptors for the same boundary dimension.
        ends: Inclusive final thread index per group.

    Returns:
        None. Write to the selected layout's buffers.
    """
    _initialize_trees(wp.tid(), rows, ends)


@wp.kernel(enable_backward=False, module="unique")
def initialize_mixed_trees_cuda_kernel(
    spatial_count: int,
    planar_start: int,
    spatial_rows: wp.array[SpatialTreeGroup],
    spatial_ends: wp.array[int],
    planar_rows: wp.array[PlanarTreeGroup],
    planar_ends: wp.array[int],
) -> None:
    """Initialize root motion and physical properties across layouts.

    Args:
        spatial_count: Active spatial threads.
        planar_start: First warp aligned planar thread.
        spatial_rows: Spatial tree buffers.
        spatial_ends: Inclusive spatial layout bounds.
        planar_rows: Planar tree buffers.
        planar_ends: Inclusive planar layout bounds.

    Returns:
        None. Update the selected tree in its native representation.
    """
    thread = wp.tid()
    if thread < spatial_count:
        _initialize_trees(thread, spatial_rows, spatial_ends)
    elif thread >= planar_start:
        _initialize_trees(thread - planar_start, planar_rows, planar_ends)


@wp.func
def _compose_trees(
    thread: int, rows: wp.array[Any], ends: wp.array[int], starts: wp.array2d[int]
) -> None:
    """Compose independent branches at one motion depth across layouts.

    Args:
        thread: Local thread within this boundary dimension.
        rows: Recursive descriptors for the same boundary dimension.
        ends: Inclusive final thread index per group.
        starts: First branch and branch count per layout at this depth.

    Returns:
        None. Write to the selected layout's buffers.
    """
    index, local = locate_work(ends, thread)
    row = rows[index]
    count = row.operands.shape[0]
    width = row.motion_width
    task = local // width
    branch = task // count
    if starts[index, 1] <= branch:
        return
    compose_branches_cuda(
        branch,
        task % count,
        local % width,
        width,
        row.motion,
        row.factors,
        row.prefixes,
        row.nodes,
        row.ranges,
        starts[index, 0],
        not row.dynamics.inertia_only,
    )


@wp.kernel(enable_backward=False, module="unique")
def compose_trees_cuda_kernel(
    rows: wp.array[Any], ends: wp.array[int], starts: wp.array2d[int]
) -> None:
    """Compose independent branches at one motion depth across layouts.

    Args:
        rows: Recursive descriptors for the same boundary dimension.
        ends: Inclusive final thread index per group.
        starts: First branch and branch count per layout at this depth.

    Returns:
        None. Write to the selected layout's buffers.
    """
    _compose_trees(wp.tid(), rows, ends, starts)


@wp.kernel(enable_backward=False, module="unique")
def compose_mixed_trees_cuda_kernel(
    spatial_count: int,
    planar_start: int,
    spatial_rows: wp.array[SpatialTreeGroup],
    spatial_ends: wp.array[int],
    spatial_starts: wp.array2d[int],
    planar_rows: wp.array[PlanarTreeGroup],
    planar_ends: wp.array[int],
    planar_starts: wp.array2d[int],
) -> None:
    """Compose independent branches at one motion depth across layouts.

    Args:
        spatial_count: Active spatial threads.
        planar_start: First warp aligned planar thread.
        spatial_rows: Spatial tree buffers.
        spatial_ends: Inclusive spatial layout bounds.
        spatial_starts: Spatial branch ranges at this depth.
        planar_rows: Planar tree buffers.
        planar_ends: Inclusive planar layout bounds.
        planar_starts: Planar branch ranges at this depth.

    Returns:
        None. Update the selected tree in its native representation.
    """
    thread = wp.tid()
    if thread < spatial_count:
        _compose_trees(thread, spatial_rows, spatial_ends, spatial_starts)
    elif thread >= planar_start:
        _compose_trees(thread - planar_start, planar_rows, planar_ends, planar_starts)


@wp.func
def _project_trees(thread: int, rows: wp.array[Any], ends: wp.array[int]) -> None:
    """Project site masses and loads across layouts.

    Args:
        thread: Local thread within this boundary dimension.
        rows: Recursive descriptors for the same boundary dimension.
        ends: Inclusive final thread index per group.

    Returns:
        None. Write to the selected layout's buffers.
    """
    index, local = locate_work(ends, thread)
    row = rows[index]
    count = row.operands.shape[0]
    row.motion.strain_basis.component_slots = row.component_slots
    row.motion.strain_basis.contractions = row.contractions
    project_block_sites_cuda(
        local // count,
        local % count,
        row.operands,
        row.configuration_offset,
        row.num_dofs,
        row.motion,
        row.dynamics,
        row.sites,
    )


@wp.kernel(enable_backward=False, module="unique")
def project_trees_cuda_kernel(rows: wp.array[Any], ends: wp.array[int]) -> None:
    """Project site masses and loads across layouts.

    Args:
        rows: Recursive descriptors for the same boundary dimension.
        ends: Inclusive final thread index per group.

    Returns:
        None. Write to the selected layout's buffers.
    """
    _project_trees(wp.tid(), rows, ends)


@wp.kernel(enable_backward=False, module="unique")
def project_mixed_trees_cuda_kernel(
    spatial_count: int,
    planar_start: int,
    spatial_rows: wp.array[SpatialTreeGroup],
    spatial_ends: wp.array[int],
    planar_rows: wp.array[PlanarTreeGroup],
    planar_ends: wp.array[int],
) -> None:
    """Project site masses and loads across layouts.

    Args:
        spatial_count: Active spatial threads.
        planar_start: First warp aligned planar thread.
        spatial_rows: Spatial tree buffers.
        spatial_ends: Inclusive spatial layout bounds.
        planar_rows: Planar tree buffers.
        planar_ends: Inclusive planar layout bounds.

    Returns:
        None. Update the selected tree in its native representation.
    """
    thread = wp.tid()
    if thread < spatial_count:
        _project_trees(thread, spatial_rows, spatial_ends)
    elif thread >= planar_start:
        _project_trees(thread - planar_start, planar_rows, planar_ends)


@wp.func
def _project_tree_columns(
    thread: int, rows: wp.array[Any], ends: wp.array[int]
) -> None:
    """Project independent motion columns across compatible tree layouts.

    Args:
        thread: Local thread within this boundary dimension.
        rows: Device views in layout order.
        ends: Inclusive last worker index per layout.

    Returns:
        None. Write loads, momenta and inertia triangles for each layout.
    """
    index, local = locate_work(ends, thread)
    group = rows[index]
    count = group.operands.shape[0]
    project_block_column_cuda(
        local // count,
        local % count,
        group.operands,
        group.motion,
        group.dynamics,
        group.sites,
    )


@wp.kernel(enable_backward=False, module="unique")
def project_tree_columns_cuda_kernel(rows: wp.array[Any], ends: wp.array[int]) -> None:
    """Project independent motion columns across compatible tree layouts.

    Args:
        rows: Device views in layout order.
        ends: Inclusive last worker index per layout.

    Returns:
        None. Write loads, momenta and inertia triangles for each layout.
    """
    _project_tree_columns(wp.tid(), rows, ends)


@wp.kernel(enable_backward=False, module="unique")
def project_mixed_tree_columns_cuda_kernel(
    spatial_count: int,
    planar_start: int,
    spatial_rows: wp.array[SpatialTreeGroup],
    spatial_ends: wp.array[int],
    planar_rows: wp.array[PlanarTreeGroup],
    planar_ends: wp.array[int],
) -> None:
    """Project independent motion columns across compatible tree layouts.

    Args:
        spatial_count: Active spatial threads.
        planar_start: First warp aligned planar thread.
        spatial_rows: Spatial tree buffers.
        spatial_ends: Inclusive spatial layout bounds.
        planar_rows: Planar tree buffers.
        planar_ends: Inclusive planar layout bounds.

    Returns:
        None. Update the selected tree in its native representation.
    """
    thread = wp.tid()
    if thread < spatial_count:
        _project_tree_columns(thread, spatial_rows, spatial_ends)
    elif thread >= planar_start:
        _project_tree_columns(thread - planar_start, planar_rows, planar_ends)


@wp.kernel(enable_backward=False, module="unique")
def recover_trees_cuda_kernel(
    rows: wp.array[Any], ends: wp.array[int], starts: wp.array[int]
) -> None:
    """Recover accelerations after solving parent blocks across layouts.

    Args:
        rows: Recursive descriptors for the same boundary dimension.
        ends: Inclusive final thread index per group.
        starts: First branch of each group at this depth.

    Returns:
        None. Write to the selected layout's buffers.
    """
    index, local = locate_work(ends, wp.tid())
    row = rows[index]
    count = row.recovery_width
    groups = row.recovery_groups
    world, lane = world_and_lane(local % count, groups)
    if world >= row.operands.shape[0]:
        return
    recover_cuda_branch(
        row.factors,
        row.motion,
        row.blocks,
        row.block_ranges,
        starts[index] + local // count,
        world,
        lane,
        groups,
        row.result,
        row.block_status,
    )


@wp.kernel(enable_backward=False, module="unique")
def finish_trees_cuda_kernel(rows: wp.array[Any], ends: wp.array[int]) -> None:
    """Reduce block failures to the owning world across layouts.

    Args:
        rows: Recursive descriptors for the same boundary dimension.
        ends: Inclusive final thread index per group.

    Returns:
        None. Write to the selected layout's buffers.
    """
    index, local = locate_work(ends, wp.tid())
    row = rows[index]
    finish_tree_cuda(local, row.block_status, row.result, row.status)


def elimination_kernel(
    config: EliminationConfig, width: int, *, packed: bool
) -> wp.Kernel:
    """Select storage for the connected blocks at one dependency depth.

    Args:
        config: Boundary dimension and maximum shared storage capacity.
        width: Largest local coordinate count among the scheduled blocks.
        packed: All participating descriptors have verified packed strides.

    Returns:
        Smallest fitting kernel, the largest for device scratch overflow,
        or the general kernel for scalar or strided layouts.
    """
    if config.threads_per_group == 1 or not packed:
        return PACKED_ELIMINATION_KERNELS[config]
    kernels = _packed_elimination_kernels(config)
    for capacity, kernel in kernels:
        if width <= capacity:
            return kernel
    return kernels[-1][1]


@cache
def _packed_elimination_kernels(
    config: EliminationConfig,
) -> tuple[tuple[int, wp.Kernel], ...]:
    """Register all capacities together before Warp compiles the boundary module.

    Args:
        config: Cooperative launch settings and shared storage limit.

    Returns:
        Kernels in ascending capacity. The middle size fits the parent
        boundary, one load and the local coordinates in one warp of rows.
    """
    boundary = 3 if config.is_planar else 6
    capacities = (boundary, config.block_dim - boundary - 1, config.shared_width)
    return tuple(
        (capacity, _packed_elimination_kernel(replace(config, shared_width=capacity)))
        for capacity in capacities
    )


def _packed_elimination_kernel(config: EliminationConfig) -> wp.Kernel:
    """Specialize packed storage once per boundary dimension and shared width.

    Args:
        config: Cooperative block dimensions verified at binding.

    Returns:
        Kernel sharing the single-layout factorization and root recovery.
    """
    descriptor = PlanarTreeGroup if config.is_planar else SpatialTreeGroup
    eliminate = make_block_elimination_cuda(config, packed_type=descriptor)
    groups = config.groups

    boundary = "planar" if config.is_planar else "spatial"

    @wp.kernel(
        enable_backward=False,
        module=f"{__name__}.{boundary}_elimination",
        name=f"{boundary}_{config.shared_width}_eliminate_packed_branches_cuda_kernel",
    )
    def eliminate_packed_branches_cuda_kernel(
        rows: wp.array[descriptor], ends: wp.array[int], starts: wp.array[int]
    ) -> None:
        """Eliminate connected branches while loading one block at a time.

        Args:
            rows: Bound workspace descriptors.
            ends: Inclusive final thread index per layout.
            starts: First branch at this depth per layout.

        Returns:
            None. Store factors and solve the root branch.
        """
        index, local = locate_work(ends, wp.tid())
        width = rows[index].elimination_width
        world, lane = world_and_lane(local % width, groups)
        if world >= rows[index].result.shape[0]:
            return
        branch = starts[index] + local // width
        ranges = rows[index].block_ranges
        nodes = rows[index].blocks
        for step in range(ranges[branch + 1] - ranges[branch]):
            block = nodes[ranges[branch + 1] - 1 - step]
            refresh_block_material_cuda(
                rows[index].dynamics, rows[index].factors, world, block, lane, groups
            )
            eliminate(rows, index, world, block, lane)
        if starts[index] == 0 and not rows[index].dynamics.inertia_only:
            recover_cuda_branch(
                rows[index].factors,
                rows[index].motion,
                nodes,
                ranges,
                branch,
                world,
                lane,
                groups,
                rows[index].result,
                rows[index].block_status,
            )

    return eliminate_packed_branches_cuda_kernel
