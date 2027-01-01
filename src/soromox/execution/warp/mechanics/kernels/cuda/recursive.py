# ruff: noqa: UP018
"""Independent branch work for recursive CUDA forward dynamics."""

from dataclasses import replace
from typing import Any

import warp as wp

from .....mechanics import layout, traversal
from .....status import StatusCode
from ....scheduling.cuda.ranges import locate_work
from ...assembly import (
    DynamicsWorkspace,
    eval_site_mass_properties,
    has_projection,
)
from ...kinematics import active_columns
from ...mechanical_properties import update_cached_params
from ...motion import (
    MotionWorkspace,
    SpatialMotion,
    block_columns,
    load_motion,
    transport,
)
from ...recursive import (
    PlanarBlockSiteContributions,
    PlanarRecursiveFactors,
    SpatialBlockSiteContributions,
    SpatialRecursiveFactors,
    _zero_boundary_vector,
    eliminate_block,
    eval_site_inertia_and_wrench,
    recover_block,
    recover_boundary_acceleration,
)
from ...strain_basis import strain_basis_column
from .block_elimination import (
    COOPERATIVE,
    FUSED,
    EliminationConfig,
    make_block_elimination_cuda,
    substitute_child_cuda,
    sync_recovery_cuda,
)
from .motion import compose_cuda_node_pose, initialize_cuda_motion
from .projection import eval_cuda_projection_site, resolve_cuda_site_index

wp.set_module_options({"enable_backward": False})
_INVALID = wp.constant(int(StatusCode.INVALID_INPUT))


@wp.func
def initialize_tree_cuda(
    world: int,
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
        world: Local world row.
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

    ok = initialize_cuda_motion(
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
def initialize_tree_cuda_kernel(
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
    initialize_tree_cuda(
        world,
        packed_params,
        configuration_offset,
        num_dofs,
        motion_workspace,
        dynamics_workspace,
        valid,
        fixed_sites,
        status_codes,
    )


@wp.func_native("""
#ifdef __CUDA_ARCH__
const int first = (threadIdx.x % 32) / width * width;
__syncwarp((0xffffffffu >> (32-width)) << first);
#endif
""")
def _sync_motion_columns(width: int) -> None:
    """Make a parent pose and its columns visible before visiting children.

    Args:
        width: Aligned power of two lanes assigned to one branch and world.

    Returns:
        None. Synchronize only the lanes sharing the node.
    """
    ...


@wp.func
def _transport_column(
    motion: MotionWorkspace,
    base: SpatialMotion,
    world: int,
    parent: int,
    columns: wp.array3d[Any],
    node: int,
    index: int,
) -> Any:
    """Transport one local column using its stored dimension.

    Args:
        motion: Motion buffers for the current model.
        base: Parent pose for spatial transport.
        world: Local world row.
        parent: Composed parent node.
        columns: Velocity columns in the selected layout.
        node: Current motion node.
        index: Local velocity index.

    Returns:
        Column about the world origin.
    """
    if wp.static(len(columns.dtype) == 3):
        return transport(
            motion.planar_poses[world, parent], columns[world, node, index]
        )
    else:
        return transport(base, columns[world, node, index])


@wp.func
def compose_branches_cuda(
    task: int,
    world: int,
    lane: int,
    width: int,
    motion_workspace: MotionWorkspace,
    recursive_factors: Any,
    prefixes: wp.array[int],
    nodes: wp.array[int],
    ranges: wp.array[int],
    first_branch: int,
    compute_bias_acceleration: bool,
) -> None:
    """Advance each independent branch from its already composed parent.

    Args:
        task: Branch within the current depth.
        world: Local world row.
        lane: Local column index in the subgroup.
        width: Lanes cooperating on this world.
        motion_workspace: Motion increments and local columns.
        recursive_factors: Local block metadata.
        prefixes: Prefix record per node, negative for a new block.
        nodes: Motion indices in branch order.
        ranges: Half-open offsets for each branch.
        first_branch: First branch in the current level.
        compute_bias_acceleration: Propagate velocity and convective acceleration.

    Returns:
        None. Store world motions and block-local columns for the next level.
    """

    columns = block_columns(motion_workspace, recursive_factors.boundary_vectors)
    branch = first_branch + task
    for i in range(ranges[branch], ranges[branch + 1]):
        node = nodes[i]
        if node == 0:
            continue
        parent = int(motion_workspace.steps[node, traversal.PARENT])
        base = SpatialMotion()
        if motion_workspace.planar_poses.shape[0] == 0:
            base = load_motion(motion_workspace, world, parent)
        if lane == 0:
            compose_cuda_node_pose(
                motion_workspace, world, node, base, compute_bias_acceleration
            )
        start, stop = active_columns(motion_workspace, node)
        prefix = prefixes[node]
        shift = int(0)
        prefix_width = int(0)
        if prefix >= 0:
            shift = recursive_factors.column_prefixes[prefix, 2]
            prefix_width = recursive_factors.column_prefixes[prefix, 3]
        for j in range(lane, columns.shape[2], width):
            column = _zero_boundary_vector(recursive_factors.boundary_vectors)
            if j < stop - start:
                column = _transport_column(
                    motion_workspace, base, world, parent, columns, node, j
                )
            if shift == 0 and j < prefix_width:
                previous = recursive_factors.column_prefixes[prefix, 1]
                column += columns[world, previous, j]
            columns[world, node, j] = column
        _sync_motion_columns(width)
        if shift != 0:
            # Move overlapping columns from high to low. All lanes must
            # read this wave before a neighbour can overwrite its source.
            previous = recursive_factors.column_prefixes[prefix, 1]
            same_cell = int(motion_workspace.steps[previous, traversal.START]) == start
            for offset in range(0, prefix_width, width):
                j = prefix_width - 1 - offset - lane
                shifted_column = _zero_boundary_vector(
                    recursive_factors.boundary_vectors
                )
                if j >= 0:
                    shifted_column = columns[world, node, j]
                    if same_cell:
                        shifted_column += columns[world, previous, shift + j]
                _sync_motion_columns(width)
                if j >= 0:
                    columns[world, node, shift + j] = shifted_column
            for k in range(lane, shift, width):
                columns[world, node, k] = columns[world, previous, k]
            _sync_motion_columns(width)


@wp.kernel(enable_backward=False, module="unique")
def compose_branches_cuda_kernel(
    motion_workspace: MotionWorkspace,
    recursive_factors: Any,
    prefixes: wp.array[int],
    nodes: wp.array[int],
    ranges: wp.array[int],
    first_branch: int,
    compute_bias_acceleration: bool,
    width: int,
) -> None:
    """Advance each independent branch from its already composed parent.

    Args:
        motion_workspace: Motion increments and local columns.
        recursive_factors: Local block metadata.
        prefixes: Prefix record per node, negative for a new block.
        nodes: Motion indices in branch order.
        ranges: Half-open offsets for each branch.
        first_branch: First branch in the current level.
        compute_bias_acceleration: Propagate velocity and convective acceleration.
        width: Number of lanes in each branch subgroup.

    Returns:
        None. Store world motions and block-local columns for the next level.
    """
    task, world, lane = wp.tid()
    compose_branches_cuda(
        task,
        world,
        lane,
        width,
        motion_workspace,
        recursive_factors,
        prefixes,
        nodes,
        ranges,
        first_branch,
        compute_bias_acceleration,
    )


@wp.func
def project_block_sites_cuda(
    site: int,
    world: int,
    packed_params: wp.array2d[wp.float64],
    configuration_offset: int,
    num_dofs: int,
    motion_workspace: MotionWorkspace,
    dynamics_workspace: DynamicsWorkspace,
    sites: Any,
) -> None:
    """Project independent mass sites before the inward tree traversal.

    Args:
        site: Local mass sample.
        world: Local world row.
        packed_params: Physical fields, state and applied loads.
        configuration_offset: Velocity aligned configuration start.
        num_dofs: Velocity width.
        motion_workspace: Composed poses and local motion columns.
        dynamics_workspace: Mass, material and implicit stiffness storage.
        sites: Private output ranges and buffers for each site.

    Returns:
        None. Each thread writes one site in one world.
    """

    site_range = sites.ranges[site]
    node = site_range[0]
    width = site_range[1]
    if width == 0:
        return
    physical_site = resolve_cuda_site_index(dynamics_workspace, site)
    mass, stress, ds = eval_cuda_projection_site(
        dynamics_workspace,
        motion_workspace,
        packed_params,
        world,
        configuration_offset,
        num_dofs,
        physical_site,
    )
    dynamics_workspace.masses[world, physical_site] = mass
    if mass.mass < wp.float64(0.0):
        return
    # A fixed transform may separate the mass site from its last moving node.
    material_node = motion_workspace.targets[physical_site]
    strain_range = dynamics_workspace.site_stiffness_ranges[physical_site]
    fraction = dynamics_workspace.mass_sites[physical_site, layout.FRACTION]
    for j in range(strain_range[0], strain_range[1]):
        if dynamics_workspace.inertia_only:
            break
        column = strain_basis_column(
            motion_workspace.steps,
            motion_workspace.strain_basis,
            world,
            packed_params[
                world, int(motion_workspace.steps[material_node, traversal.FIELD])
            ],
            material_node,
            j,
            fraction,
            traversal.END,
        )
        sites.passive_force[site_range[2] + j - strain_range[0], world] = ds * wp.dot(
            column, stress
        )
    gravity = wp.vec3d(
        packed_params[world, 0], packed_params[world, 1], packed_params[world, 2]
    )
    inertia, wrench = eval_site_inertia_and_wrench(
        dynamics_workspace,
        motion_workspace,
        world,
        physical_site,
        gravity,
        sites.wrench,
    )
    reuse = has_projection(dynamics_workspace, world)
    boundary = sites.boundary_offsets[site]
    if boundary[0] >= 0:
        if not reuse:
            sites.inertia[boundary[0], world] = inertia
        sites.wrench[boundary[0], world] = wrench
    for a in range(width):
        screw = block_columns(motion_workspace, sites.wrench)[world, node, a]
        if not dynamics_workspace.inertia_only:
            sites.effort[site_range[2] + a, world] = wp.dot(wrench, screw)
        if reuse:
            continue
        momentum = inertia * screw
        sites.momentum[boundary[1] + a, world] = momentum


@wp.func
def project_inertia_row_cuda(
    site: int,
    row: int,
    world: int,
    motion: MotionWorkspace,
    dynamics: DynamicsWorkspace,
    sites: Any,
) -> None:
    """Contract one momentum column with its lower triangle of motion columns.

    Args:
        site: Packed projection site.
        row: Local coordinate in the owning block.
        world: Local world.
        motion: World motion at the site's last moving node.
        dynamics: Projection reuse flags and mass indices.
        sites: Per-site momentum columns and packed triangle.

    Returns:
        None. Each worker owns a disjoint range of triangle entries.
    """
    region = sites.ranges[site]
    if row >= region[1] or has_projection(dynamics, world):
        return
    physical_site = resolve_cuda_site_index(dynamics, site)
    if dynamics.masses[world, physical_site].mass < wp.float64(0.0):
        return
    momentum = sites.momentum[sites.boundary_offsets[site][1] + row, world]
    start = region[3] + row * (row + 1) // 2
    for k in range(row + 1):
        column = block_columns(motion, sites.wrench)[world, region[0], k]
        sites.inertia_triangle[start + k, world] = wp.dot(momentum, column)


@wp.kernel(enable_backward=False, module="unique")
def project_inertia_rows_cuda_kernel(
    motion: MotionWorkspace, dynamics: DynamicsWorkspace, sites: Any
) -> None:
    """Form the packed inertia triangles of a homogeneous CUDA group.

    Args:
        motion: Composed motion and local columns.
        dynamics: World projection metadata.
        sites: Shared momentum and destination triangles.

    Returns:
        None. Launch over sites, local rows and worlds.
    """
    site, row, world = wp.tid()
    project_inertia_row_cuda(site, row, world, motion, dynamics, sites)


@wp.kernel(enable_backward=False, module="unique")
def project_block_sites_cuda_kernel(
    packed_params: wp.array2d[wp.float64],
    configuration_offset: int,
    num_dofs: int,
    motion_workspace: MotionWorkspace,
    dynamics_workspace: DynamicsWorkspace,
    sites: Any,
) -> None:
    """Project independent mass sites before the inward tree traversal.

    Args:
        packed_params: Physical fields, state and applied loads.
        configuration_offset: Velocity aligned configuration start.
        num_dofs: Velocity width.
        motion_workspace: Composed poses and local motion columns.
        dynamics_workspace: Mass, material and implicit stiffness storage.
        sites: Private output ranges and buffers for each site.

    Returns:
        None. Each thread writes one site in one world.
    """
    site, world = wp.tid()
    project_block_sites_cuda(
        site,
        world,
        packed_params,
        configuration_offset,
        num_dofs,
        motion_workspace,
        dynamics_workspace,
        sites,
    )


@wp.func
def recover_cuda_branch(
    recursive_factors: Any,
    motion_workspace: MotionWorkspace,
    nodes: wp.array[int],
    ranges: wp.array[int],
    branch: int,
    world: int,
    lane: int,
    groups: int,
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
        lane: Lane within the cooperating group.
        groups: Interleaved worlds per warp, 32 for scalar substitution.
        result: Reduced loads overwritten with accelerations.
        block_status_codes: Per-block diagnostics from elimination.

    Returns:
        None. Record nonfinite substitutions without hiding failed pivots.
    """
    columns = block_columns(motion_workspace, recursive_factors.boundary_vectors)
    for i in range(ranges[branch], ranges[branch + 1]):
        block = nodes[i]
        parent = recursive_factors.elimination_blocks[block, 2]
        if groups == 32:
            if parent >= 0:
                block_status_codes[block, world] = block_status_codes[parent, world]
            if block_status_codes[block, world] == 0:
                block_status_codes[block, world] = recover_block(
                    recursive_factors,
                    columns,
                    world,
                    block,
                    recursive_factors.boundary_vectors,
                    result,
                )
            continue
        # Cooperative elimination already solved independent roots.
        if parent < 0:
            continue
        if lane == 0:
            block_status_codes[block, world] = block_status_codes[parent, world]
            if block_status_codes[parent, world] == 0:
                recover_boundary_acceleration(
                    recursive_factors,
                    columns,
                    world,
                    block,
                    recursive_factors.boundary_vectors,
                    result,
                )
        sync_recovery_cuda(groups)
        if block_status_codes[block, world] == 0:
            first = recursive_factors.elimination_blocks[block, 0]
            stop = recursive_factors.elimination_blocks[block, 1]
            acceleration = recursive_factors.boundary_vectors[world, block]
            for j in range(first + lane, stop, 32 // groups):
                result[world, j] -= wp.dot(
                    acceleration, recursive_factors.inertia_coupling_columns[world, j]
                )
            substitute_child_cuda(
                recursive_factors.local_ldl_factors,
                result,
                block_status_codes,
                world,
                block,
                first,
                stop,
                lane,
                groups,
                _INVALID,
            )


def _make_elimination_kernels(
    elimination_config: EliminationConfig,
) -> tuple[wp.Kernel, wp.Kernel]:
    """Specialize the inward CUDA pass for the prepared site layout.

    Args:
        elimination_config: Launch and storage settings shared with workspace allocation.

    Returns:
        Single-layout and packed kernels sharing one block elimination function.
    """

    factor_type = (
        PlanarRecursiveFactors
        if elimination_config.is_planar
        else SpatialRecursiveFactors
    )
    site_type = (
        PlanarBlockSiteContributions
        if elimination_config.is_planar
        else SpatialBlockSiteContributions
    )
    use_projected_sites = elimination_config.threads_per_group > 1
    groups = elimination_config.groups
    block_dim = elimination_config.block_dim
    eliminate_projected_block = (
        make_block_elimination_cuda(elimination_config) if use_projected_sites else None
    )

    @wp.func(module="unique")
    def eliminate_branches_cuda(
        task: int,
        world: int,
        packed_params: wp.array2d[wp.float64],
        configuration_offset: int,
        num_dofs: int,
        motion_workspace: MotionWorkspace,
        dynamics_workspace: DynamicsWorkspace,
        recursive_factors: factor_type,
        projected_sites: site_type,
        nodes: wp.array[int],
        ranges: wp.array[int],
        first_branch: int,
        result: wp.array2d[wp.float64],
        block_status_codes: wp.array2d[int],
    ) -> None:
        """Assemble and eliminate independent branches from leaves inward.

        Args:
            task: Branch within the current depth.
            world: Local world row.
            packed_params: Packed inputs.
            configuration_offset: Velocity-aligned configuration start.
            num_dofs: Velocity width.
            motion_workspace: World motions and block columns.
            dynamics_workspace: Mass and effort storage.
            recursive_factors: Coordinate blocks and retained factors.
            projected_sites: Independent local contributions when projection is staged.
            nodes: Block indices in branch order.
            ranges: Half-open offsets for each branch.
            first_branch: First branch in this level.
            result: Reduced efforts.
            block_status_codes: Per-block diagnostics.

        Returns:
            None. Store one contribution per block for its parent to read.
        """

        lane = int(0)
        if wp.static(use_projected_sites):
            # Interleave worlds. A padded group exits with all its lanes.
            lane = (world % block_dim) // groups
            world = world // block_dim * groups + world % groups
            if world >= result.shape[0]:
                return
        branch = first_branch + task
        gravity = wp.vec3d(
            packed_params[world, 0], packed_params[world, 1], packed_params[world, 2]
        )
        for step in range(ranges[branch + 1] - ranges[branch]):
            block = nodes[ranges[branch + 1] - 1 - step]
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
                elif wp.static(use_projected_sites):
                    if dynamics_workspace.masses[
                        world, resolve_cuda_site_index(dynamics_workspace, site)
                    ].mass < wp.float64(0.0):
                        code = _INVALID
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
            if wp.static(use_projected_sites):
                eliminate_projected_block(
                    packed_params,
                    configuration_offset,
                    num_dofs,
                    motion_workspace,
                    dynamics_workspace,
                    recursive_factors,
                    projected_sites,
                    world,
                    block,
                    lane,
                    result,
                    code,
                    block_status_codes,
                )
            else:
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
        if first_branch == 0 and not dynamics_workspace.inertia_only:
            recover_cuda_branch(
                recursive_factors,
                motion_workspace,
                nodes,
                ranges,
                branch,
                world,
                lane,
                groups,
                result,
                block_status_codes,
            )

    @wp.kernel(enable_backward=False, module="unique")
    def eliminate_branches_cuda_kernel(
        packed_params: wp.array2d[wp.float64],
        configuration_offset: int,
        num_dofs: int,
        motion_workspace: MotionWorkspace,
        dynamics_workspace: DynamicsWorkspace,
        recursive_factors: factor_type,
        projected_sites: site_type,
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
            projected_sites: Independent local contributions when projection is staged.
            nodes: Block indices in branch order.
            ranges: Half-open offsets for each branch.
            first_branch: First branch in this level.
            result: Reduced efforts.
            block_status_codes: Per-block diagnostics.

        Returns:
            None. Store one contribution per block for its parent to read.
        """
        task, world = wp.tid()
        eliminate_branches_cuda(
            task,
            world,
            packed_params,
            configuration_offset,
            num_dofs,
            motion_workspace,
            dynamics_workspace,
            recursive_factors,
            projected_sites,
            nodes,
            ranges,
            first_branch,
            result,
            block_status_codes,
        )

    @wp.kernel(enable_backward=False, module="unique")
    def eliminate_group_branches_cuda_kernel(
        rows: wp.array[Any], ends: wp.array[int], starts: wp.array[int]
    ) -> None:
        """Eliminate one depth across layouts with compatible lane counts.

        Args:
            rows: Recursive workspaces sharing the same factor format.
            ends: Inclusive final thread index per group.
            starts: First branch of each group at this depth.

        Returns:
            None. Update local factors and child contributions.
        """
        index, local = locate_work(ends, wp.tid())
        row = rows[index]
        width = row.elimination_width
        eliminate_branches_cuda(
            local // width,
            local % width,
            row.operands,
            row.offset,
            row.num_dofs,
            row.motion,
            row.dynamics,
            row.factors,
            row.sites,
            row.blocks,
            row.block_ranges,
            starts[index],
            row.result,
            row.block_status,
        )

    return eliminate_branches_cuda_kernel, eliminate_group_branches_cuda_kernel


_ELIMINATION = {
    elimination_config: _make_elimination_kernels(elimination_config)
    for config in (FUSED, *COOPERATIVE)
    for elimination_config in (config, replace(config, is_planar=True))
}


@wp.kernel(enable_backward=False, module="unique")
def recover_branches_cuda_kernel(
    recursive_factors: Any,
    motion_workspace: MotionWorkspace,
    nodes: wp.array[int],
    ranges: wp.array[int],
    first_branch: int,
    groups: int,
    result: wp.array2d[wp.float64],
    block_status_codes: wp.array2d[int],
) -> None:
    """Substitute solved parent accelerations along independent branches.

    Args:
        recursive_factors: Retained factors and boundary storage.
        motion_workspace: Local motion columns.
        nodes: Block indices in branch order.
        ranges: Half-open offsets for each branch.
        groups: Interleaved worlds per CUDA warp.
        first_branch: First branch in the current level.
        result: Reduced loads overwritten with accelerations.
        block_status_codes: Per-block diagnostics from elimination.

    Returns:
        None. Record nonfinite substitutions without hiding failed pivots.
    """
    task, thread = wp.tid()
    lane = thread % 32 // groups
    world = thread // 32 * groups + thread % groups
    if world >= result.shape[0]:
        return
    recover_cuda_branch(
        recursive_factors,
        motion_workspace,
        nodes,
        ranges,
        first_branch + task,
        world,
        lane,
        groups,
        result,
        block_status_codes,
    )


@wp.func
def finish_tree_cuda(
    world: int,
    block_status_codes: wp.array2d[int],
    result: wp.array2d[wp.float64],
    status_codes: wp.array[int],
) -> None:
    """Combine branch diagnostics after substitution.

    Args:
        world: Local world row.
        block_status_codes: Independent block results.
        result: Group accelerations.
        status_codes: Input diagnostics in world order.

    Returns:
        None. Preserve input errors and mask failed worlds with NaNs.
    """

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


@wp.kernel
def finish_tree_cuda_kernel(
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
    finish_tree_cuda(world, block_status_codes, result, status_codes)


ELIMINATION_KERNELS = {key: pair[0] for key, pair in _ELIMINATION.items()}
PACKED_ELIMINATION_KERNELS = {key: pair[1] for key, pair in _ELIMINATION.items()}
