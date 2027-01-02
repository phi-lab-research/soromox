# ruff: noqa: UP018
"""Independent branch work for recursive CUDA forward dynamics."""

from dataclasses import replace
from typing import Any

import warp as wp

from .....mechanics import layout, traversal
from .....status import StatusCode
from ....math.spatial import Vec6d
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
from .assembly import material_inertia_entry
from .block_elimination import (
    COOPERATIVE,
    FUSED,
    EliminationConfig,
    make_block_elimination_cuda,
    substitute_child_cuda,
    sync_recovery_cuda,
    world_and_lane,
)
from .motion import compose_block_poses, compose_cuda_node_pose, initialize_cuda_motion
from .projection import (
    eval_cuda_projection_site,
    project_strain_force,
    resolve_cuda_site_index,
)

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
    parallel_motion_columns: bool,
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
        parallel_motion_columns: Propagate poses before independent column transport.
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
    if parallel_motion_columns:
        if motion_workspace.planar_poses.shape[0] > 0:
            compose_block_poses(
                motion_workspace.steps,
                motion_workspace.planar_poses,
                world,
                not dynamics_workspace.inertia_only,
            )
        else:
            compose_block_poses(
                motion_workspace.steps,
                motion_workspace.poses,
                world,
                not dynamics_workspace.inertia_only,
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
    parallel_motion_columns: bool,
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
        parallel_motion_columns: Propagate poses before independent column transport.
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
        parallel_motion_columns,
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
def _project_site_column(
    site: int,
    physical_site: int,
    row: int,
    world: int,
    packed_params: wp.array2d[wp.float64],
    motion: MotionWorkspace,
    dynamics: DynamicsWorkspace,
    sites: Any,
    inertia: Any,
    wrench: Any,
    stress: Vec6d,
    weight: wp.float64,
) -> None:
    """Project one motion column and its lower triangle row.

    Args:
        site: Index in the active projection schedule.
        physical_site: Index in the physical mass and material tables.
        row: Local motion column in the owning block.
        world: Local world index.
        packed_params: Physical parameters and state.
        motion: Composed motion columns.
        dynamics: Material ranges and projection reuse flags.
        sites: Packed outputs of the projection.
        inertia: Site inertia in boundary coordinates.
        wrench: Gravity minus the inertial bias wrench.
        stress: Material stress at a quadrature sample.
        weight: Quadrature weight in length units.

    Returns:
        None. Writes the site's contribution to this row.
    """
    region = sites.ranges[site]
    column_index = region[2] + row
    screw = block_columns(motion, sites.wrench)[world, region[0], row]
    if not dynamics.inertia_only:
        sites.effort[column_index, world] = wp.dot(wrench, screw)
        # Material contributions are packed from zero within the block, even
        # when an incoming joint precedes the strain coordinates.
        strain = dynamics.site_stiffness_ranges[physical_site]
        if strain[0] + row < strain[1]:
            sites.passive_force[column_index, world] = project_strain_force(
                motion,
                packed_params,
                world,
                motion.targets[physical_site],
                strain[0] + row,
                dynamics.mass_sites[physical_site, layout.FRACTION],
                stress,
                weight,
            )
    if has_projection(dynamics, world):
        return
    momentum = inertia * screw
    offset = sites.scratch_offsets[site][2]
    if offset >= 0:
        sites.momentum[offset + row, world] = momentum
    start = region[3] + row * (row + 1) // 2
    for k in range(row + 1):
        column = block_columns(motion, sites.wrench)[world, region[0], k]
        sites.inertia_triangle[start + k, world] = wp.dot(momentum, column)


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

    if sites.ranges[site][1] == 0:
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
    offsets = sites.scratch_offsets[site]
    if offsets[0] >= 0:
        if not has_projection(dynamics_workspace, world):
            sites.inertia[offsets[0], world] = inertia
        # Boundary elimination receives both fields even for inertia responses.
        sites.wrench[offsets[0], world] = wrench
    if offsets[1] >= 0 and not dynamics_workspace.inertia_only:
        sites.stress[offsets[1], world] = stress
        sites.weights[offsets[1], world] = ds
    if sites.ranges[site][1] == 1:
        _project_site_column(
            site,
            physical_site,
            0,
            world,
            packed_params,
            motion_workspace,
            dynamics_workspace,
            sites,
            inertia,
            wrench,
            stress,
            ds,
        )


@wp.func
def project_block_column_cuda(
    column_index: int,
    world: int,
    packed_params: wp.array2d[wp.float64],
    motion: MotionWorkspace,
    dynamics: DynamicsWorkspace,
    sites: Any,
) -> None:
    """Project one active motion column and its lower triangle row.

    Args:
        column_index: Packed index of the site and local row.
        world: Local world index.
        packed_params: Physical parameters and state for the layout.
        motion: Composed motion at the last moving node.
        dynamics: Projection reuse flags and physical mass indices.
        sites: Site data shared by all columns of the same block.

    Returns:
        None. Each worker owns its load, parent coupling and triangle row.
    """
    pair = sites.active_columns[column_index]
    site = pair[0]
    row = pair[1]
    physical_site = resolve_cuda_site_index(dynamics, site)
    if dynamics.masses[world, physical_site].mass < wp.float64(0.0):
        return
    offsets = sites.scratch_offsets[site]
    stress = Vec6d()
    weight = wp.float64(0.0)
    if offsets[1] >= 0 and not dynamics.inertia_only:
        stress = sites.stress[offsets[1], world]
        weight = sites.weights[offsets[1], world]
    _project_site_column(
        site,
        physical_site,
        row,
        world,
        packed_params,
        motion,
        dynamics,
        sites,
        sites.inertia[offsets[0], world],
        sites.wrench[offsets[0], world],
        stress,
        weight,
    )


@wp.kernel(enable_backward=False, module="unique")
def project_block_columns_cuda_kernel(
    packed_params: wp.array2d[wp.float64],
    motion: MotionWorkspace,
    dynamics: DynamicsWorkspace,
    sites: Any,
) -> None:
    """Project active columns of one homogeneous CUDA group.

    Args:
        packed_params: Physical parameters and state.
        motion: Composed motion and local columns.
        dynamics: World projection metadata.
        sites: Per-site inputs and projected contributions.

    Returns:
        None. Launch over active columns and worlds.
    """
    column_index, world = wp.tid()
    project_block_column_cuda(
        column_index, world, packed_params, motion, dynamics, sites
    )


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
        # Scalar eliminate_block leaves every load unsolved, including roots.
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


@wp.func
def refresh_block_material_cuda(
    dynamics_workspace: DynamicsWorkspace,
    recursive_factors: Any,
    world: int,
    block: int,
    lane: int,
    groups: int,
) -> None:
    """Refresh implicit material terms owned by this block.

    Args:
        dynamics_workspace: Cached material entries and invalidation flags.
        recursive_factors: Local coordinate ranges.
        world: Layout local world index.
        block: Coordinate block in the inward pass.
        lane: Thread within this cooperative group.
        groups: Interleaved worlds per warp.

    Returns:
        None. Synchronize the group before reading the updated rows.
    """
    if (
        dynamics_workspace.refresh_material_corrections.shape[0] > 0
        and dynamics_workspace.refresh_material_corrections[world] != 0
    ):
        # Every block owns a disjoint set of rows. Synchronize
        # before the native pass distributes entries over lanes.
        first = recursive_factors.elimination_blocks[block, 0]
        stop = recursive_factors.elimination_blocks[block, 1]
        for row in range(first + lane, stop, 32 // groups):
            for column in range(
                dynamics_workspace.material_correction_rows[row][0], row + 1
            ):
                material_inertia_entry(dynamics_workspace, world, row, column)
        sync_recovery_cuda(groups)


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
            # Each CUDA warp processes a world on one branch.
            world, lane = world_and_lane(world, groups)
            if world >= result.shape[0]:
                return
        branch = first_branch + task
        gravity = wp.vec3d(
            packed_params[world, 0], packed_params[world, 1], packed_params[world, 2]
        )
        for step in range(ranges[branch + 1] - ranges[branch]):
            block = nodes[ranges[branch + 1] - 1 - step]
            code = int(0)
            if wp.static(not use_projected_sites):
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
            if wp.static(use_projected_sites):
                refresh_block_material_cuda(
                    dynamics_workspace, recursive_factors, world, block, lane, groups
                )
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
            row.configuration_offset,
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
    for config in (FUSED, COOPERATIVE)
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
        first_branch: First branch in the current level.
        groups: Interleaved worlds per CUDA warp.
        result: Reduced loads overwritten with accelerations.
        block_status_codes: Per-block diagnostics from elimination.

    Returns:
        None. Record nonfinite substitutions without hiding failed pivots.
    """
    task, thread = wp.tid()
    world, lane = world_and_lane(thread, groups)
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
