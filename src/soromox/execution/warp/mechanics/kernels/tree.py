# ruff: noqa: UP018
"""Independent branch work for recursive CUDA forward dynamics."""

import warp as wp

from ....mechanics import traversal
from ....status import StatusCode
from ...math.spatial import Vec6d
from ..assembly import (
    DynamicsWorkspace,
    eval_site_mass_properties,
    update_cached_params,
)
from ..kinematics import MotionWorkspace, active_columns, transport
from ..recursive import (
    RecursiveFactors,
    accumulate_columns,
    eliminate_block,
    recover_block,
)
from .motion import compose_pose, initialize_motion

wp.set_module_options({"enable_backward": False})
_INVALID = wp.constant(int(StatusCode.INVALID_INPUT))


@wp.kernel
def initialize_tree_kernel(
    packed_params: wp.array2d[wp.float64],
    configuration_offset: int,
    num_dofs: int,
    motion_workspace: MotionWorkspace,
    dynamics_workspace: DynamicsWorkspace,
    valid: wp.array2d[int],
    fixed_sites: wp.array[int],
    status_codes: wp.array[int],
) -> None:
    """Initialize loads and validate masses outside deformable blocks.

    Args:
        packed_params: Packed inputs.
        configuration_offset: Velocity-aligned configuration start.
        num_dofs: Velocity width.
        motion_workspace: Local increments and column buffers.
        dynamics_workspace: Joint, mass and effort storage.
        valid: Per-increment validity.
        fixed_sites: Rigid aggregates and sites without an owning block.
        status_codes: Group diagnostics.

    Returns:
        None. Refresh armature, passive terms, root motion and cached rigid properties.
    """
    world = wp.tid()
    ok = initialize_motion(
        packed_params,
        configuration_offset,
        num_dofs,
        motion_workspace,
        dynamics_workspace,
        valid,
        world,
    )
    refresh = update_cached_params(dynamics_workspace, packed_params, world)
    for index in range(fixed_sites.shape[0]):
        site = fixed_sites[index]
        mass = eval_site_mass_properties(
            dynamics_workspace,
            motion_workspace,
            packed_params,
            world,
            configuration_offset,
            num_dofs,
            site,
            refresh,
        )
        if mass.mass < wp.float64(0.0):
            ok = False
        dynamics_workspace.masses[world, site] = mass
    status_codes[world] = wp.where(ok, 0, _INVALID)


@wp.kernel
def compose_branches_kernel(
    motion_workspace: MotionWorkspace,
    recursive_factors: RecursiveFactors,
    prefixes: wp.array[int],
    nodes: wp.array[int],
    ranges: wp.array[int],
    first_branch: int,
) -> None:
    """Advance each independent branch from its already composed parent.

    Args:
        motion_workspace: Motion increments and local columns.
        recursive_factors: Local block metadata.
        prefixes: Prefix record per node, negative for a new block.
        nodes: Motion indices in branch order.
        ranges: Half-open offsets for each branch.
        first_branch: First branch in the current level.

    Returns:
        None. Store world motions and block-local columns for the next level.
    """
    task, world = wp.tid()
    branch = first_branch + task
    for i in range(ranges[branch], ranges[branch + 1]):
        node = nodes[i]
        if node == 0:
            continue
        parent = int(motion_workspace.steps[node, traversal.PARENT])
        base = motion_workspace.poses[world, parent]
        compose_pose(motion_workspace, world, node, base)
        start, stop = active_columns(motion_workspace, node)
        for j in range(motion_workspace.motion_columns.shape[2]):
            column = Vec6d()
            if j < stop - start:
                column = transport(
                    base, motion_workspace.motion_columns[world, node, j]
                )
            motion_workspace.motion_columns[world, node, j] = column
        if prefixes[node] >= 0:
            accumulate_columns(
                motion_workspace, recursive_factors, world, prefixes[node]
            )


@wp.func
def recover_branch(
    recursive_factors: RecursiveFactors,
    motion_workspace: MotionWorkspace,
    nodes: wp.array[int],
    ranges: wp.array[int],
    branch: int,
    world: int,
    result: wp.array2d[wp.float64],
    block_status_codes: wp.array2d[int],
) -> None:
    """Substitute solved parent accelerations along independent branches.

    Args:
        recursive_factors: Retained factors and boundary storage.
        motion_workspace: Local motion columns.
        nodes: Block indices in branch order.
        ranges: Half-open offsets for each branch.
        branch: Index of a single serial stretch.
        world: Local world index.
        result: Reduced loads overwritten with accelerations.
        block_status_codes: Per-block diagnostics from elimination.

    Returns:
        None. Record nonfinite substitutions without hiding failed pivots.
    """
    for i in range(ranges[branch], ranges[branch + 1]):
        block = nodes[i]
        parent = recursive_factors.elimination_blocks[block, 2]
        if parent >= 0:
            block_status_codes[block, world] = block_status_codes[parent, world]
        if block_status_codes[block, world] == 0:
            block_status_codes[block, world] = recover_block(
                recursive_factors, motion_workspace.motion_columns, world, result, block
            )


@wp.kernel
def eliminate_branches_kernel(
    packed_params: wp.array2d[wp.float64],
    configuration_offset: int,
    num_dofs: int,
    motion_workspace: MotionWorkspace,
    dynamics_workspace: DynamicsWorkspace,
    recursive_factors: RecursiveFactors,
    nodes: wp.array[int],
    ranges: wp.array[int],
    first_branch: int,
    result: wp.array2d[wp.float64],
    block_status_codes: wp.array2d[int],
) -> None:
    """Assemble and eliminate independent branches from leaves inward.

    Args:
        packed_params: Packed inputs.
        configuration_offset: Velocity-aligned configuration start.
        num_dofs: Velocity width.
        motion_workspace: World motions and block columns.
        dynamics_workspace: Mass and effort storage.
        recursive_factors: Coordinate blocks and retained factors.
        nodes: Block indices in branch order.
        ranges: Half-open offsets for each branch.
        first_branch: First branch in this level.
        result: Reduced efforts.
        block_status_codes: Per-block diagnostics.

    Returns:
        None. Store one contribution per block for its parent to read.
    """
    task, world = wp.tid()
    branch = first_branch + task
    gravity = wp.vec3d(
        packed_params[world, 0], packed_params[world, 1], packed_params[world, 2]
    )
    for step in range(ranges[branch + 1] - ranges[branch]):
        block = nodes[ranges[branch + 1] - 1 - step]
        # Only this block can write its strain coordinates in dynamics_workspace.terms.
        code = int(0)
        for item in range(
            recursive_factors.elimination_blocks[block, 4],
            recursive_factors.elimination_blocks[block, 5],
        ):
            site = recursive_factors.block_sources[item, 1]
            if site < 0:
                # A failed child has no usable condensed boundary inertia.
                child_code = block_status_codes[
                    recursive_factors.block_sources[item, 2], world
                ]
                if code == 0 or child_code == _INVALID:
                    code = child_code
            elif dynamics_workspace.rigid_group_sizes[site] == 0:
                mass = eval_site_mass_properties(
                    dynamics_workspace,
                    motion_workspace,
                    packed_params,
                    world,
                    configuration_offset,
                    num_dofs,
                    site,
                    True,
                )
                if mass.mass < wp.float64(0.0):
                    code = _INVALID
                dynamics_workspace.masses[world, site] = mass
        if code == 0:
            code = eliminate_block(
                packed_params,
                configuration_offset,
                num_dofs,
                motion_workspace,
                dynamics_workspace,
                recursive_factors,
                world,
                block,
                gravity,
                result,
            )
        block_status_codes[block, world] = code

    # No other branch contributes to a root after its inward pass.
    if first_branch == 0:
        recover_branch(
            recursive_factors,
            motion_workspace,
            nodes,
            ranges,
            branch,
            world,
            result,
            block_status_codes,
        )


@wp.kernel
def recover_branches_kernel(
    recursive_factors: RecursiveFactors,
    motion_workspace: MotionWorkspace,
    nodes: wp.array[int],
    ranges: wp.array[int],
    first_branch: int,
    result: wp.array2d[wp.float64],
    block_status_codes: wp.array2d[int],
) -> None:
    """Substitute solved parent accelerations along independent branches.

    Args:
        recursive_factors: Retained factors and boundary storage.
        motion_workspace: Local motion columns.
        nodes: Block indices in branch order.
        ranges: Half-open offsets for each branch.
        first_branch: First branch in the current level.
        result: Reduced loads overwritten with accelerations.
        block_status_codes: Per-block diagnostics from elimination.

    Returns:
        None. Record nonfinite substitutions without hiding failed pivots.
    """
    task, world = wp.tid()
    recover_branch(
        recursive_factors,
        motion_workspace,
        nodes,
        ranges,
        first_branch + task,
        world,
        result,
        block_status_codes,
    )


@wp.kernel
def finish_tree_kernel(
    block_status_codes: wp.array2d[int],
    result: wp.array2d[wp.float64],
    status_codes: wp.array[int],
) -> None:
    """Combine branch diagnostics after substitution.

    Args:
        block_status_codes: Independent block results.
        result: Group accelerations.
        status_codes: Input diagnostics in world order.

    Returns:
        None. Preserve input errors and mask failed worlds with NaNs.
    """
    world = wp.tid()
    code = status_codes[world]
    if code == 0:
        for block in range(block_status_codes.shape[0]):
            if block_status_codes[block, world] == _INVALID:
                code = _INVALID
                break
            code = wp.max(code, block_status_codes[block, world])
    status_codes[world] = code
    if code != 0:
        for j in range(result.shape[1]):
            result[world, j] = wp.float64(wp.nan)
