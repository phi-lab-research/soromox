"""Share motion and dependency levels across independent CUDA trees."""

from typing import Any

import warp as wp

from ....scheduling.cuda.ranges import locate_work
from ...assembly import DynamicsWorkspace
from ...motion import MotionWorkspace, column_count
from ...recursive import (
    PlanarBlockSiteContributions,
    PlanarRecursiveFactors,
    SpatialBlockSiteContributions,
    SpatialRecursiveFactors,
)
from .block_elimination import world_and_lane
from .motion import evaluate_increment_cuda, evaluate_strain_column_cuda
from .recursive import (
    compose_branches_cuda,
    finish_tree_cuda,
    initialize_tree_cuda,
    project_block_sites_cuda,
    project_inertia_row_cuda,
    recover_cuda_branch,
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
            strain_column_ranges: Node, component and half-open range of active columns.
            strain_column_indices: Ordered indices of the contributing coordinates.
            component_slots: Packed slot per node and component, or -1 when inactive.
            contractions: Sampled strain values and rates.
            operands: Physical fields, state and applied loads.
            offset: Configuration offset aligned to velocity indices.
            num_dofs: Velocity width.
            motion: Node motion and columns.
            dynamics: Inertial and passive properties.
            valid: Increment validity.
            fixed_sites: Sites outside deformable blocks.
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

        strain_column_ranges: wp.array[wp.vec4i]
        strain_column_indices: wp.array[int]
        component_slots: wp.array2d[int]
        contractions: wp.array3d[wp.float64]
        operands: wp.array2d[wp.float64]
        offset: int
        num_dofs: int
        motion: MotionWorkspace
        dynamics: DynamicsWorkspace
        valid: wp.array2d[int]
        fixed_sites: wp.array[int]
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


@wp.kernel(enable_backward=False, module="unique")
def increment_trees_cuda_kernel(rows: wp.array[Any], ends: wp.array[int]) -> None:
    """Evaluate independent local increments across layouts.

    Args:
        rows: Recursive descriptors for the same boundary dimension.
        ends: Inclusive final thread index per group.

    Returns:
        None. Write to the selected layout's buffers.
    """
    index, local = locate_work(ends, wp.tid())
    row = rows[index]
    count = row.operands.shape[0]
    row.motion.strain_basis.component_slots = row.component_slots
    row.motion.strain_basis.contractions = row.contractions
    evaluate_increment_cuda(
        local // count,
        local % count,
        row.operands,
        row.offset,
        row.num_dofs,
        row.motion,
        not row.dynamics.inertia_only,
        row.valid,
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
    index, local = locate_work(ends, wp.tid())
    row = rows[index]
    initialize_tree_cuda(
        local,
        row.operands,
        row.offset,
        row.num_dofs,
        row.motion,
        row.dynamics,
        row.valid,
        row.fixed_sites,
        row.status,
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
    index, local = locate_work(ends, wp.tid())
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
def project_trees_cuda_kernel(rows: wp.array[Any], ends: wp.array[int]) -> None:
    """Project site masses and loads across layouts.

    Args:
        rows: Recursive descriptors for the same boundary dimension.
        ends: Inclusive final thread index per group.

    Returns:
        None. Write to the selected layout's buffers.
    """
    index, local = locate_work(ends, wp.tid())
    row = rows[index]
    count = row.operands.shape[0]
    row.motion.strain_basis.component_slots = row.component_slots
    row.motion.strain_basis.contractions = row.contractions
    project_block_sites_cuda(
        local // count,
        local % count,
        row.operands,
        row.offset,
        row.num_dofs,
        row.motion,
        row.dynamics,
        row.sites,
    )


@wp.kernel(enable_backward=False, module="unique")
def project_tree_rows_cuda_kernel(rows: wp.array[Any], ends: wp.array[int]) -> None:
    """Assemble independent triangle rows across compatible tree layouts.

    Args:
        rows: Device views in layout order.
        ends: Inclusive last worker index per layout.

    Returns:
        None. Write directly into each group's packed site triangles.
    """
    index, local = locate_work(ends, wp.tid())
    group = rows[index]
    count = group.operands.shape[0]
    width = column_count(group.motion)
    job = local // count
    project_inertia_row_cuda(
        job // width,
        job % width,
        local % count,
        group.motion,
        group.dynamics,
        group.sites,
    )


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


@wp.kernel(enable_backward=False, module="unique")
def evaluate_trees_columns_cuda_kernel(
    rows: wp.array[Any], ends: wp.array[int]
) -> None:
    """Evaluate variable strain directions across packed trees.

    Args:
        rows: Packed layouts.
        ends: Inclusive final worker per layout.

    Returns:
        None. Write one local column per worker.
    """
    index, local = locate_work(ends, wp.tid())
    row = rows[index]
    count = row.operands.shape[0]
    evaluate_strain_column_cuda(row.motion, row.operands, local // count, local % count)
