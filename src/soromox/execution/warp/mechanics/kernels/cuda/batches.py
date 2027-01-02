"""Project and reduce mass samples across models with different dimensions."""

import warp as wp

from .....mechanics import traversal
from ....math.spatial import Vec6d
from ....scheduling.cuda.ranges import locate_work
from ...assembly import DynamicsWorkspace
from ...mechanical_properties import MassProperties
from ...motion import MotionWorkspace
from .assembly import assemble_tile_or_force, validate_term
from .dense_solve import factor_dense_cuda
from .motion import (
    compose_block_column,
    compose_motion_column_cuda,
    compose_motion_cuda,
    compose_terminal_motion_cuda,
    evaluate_increment_cuda,
    evaluate_strain_column_cuda,
)
from .projection import (
    CudaSiteContributions,
    eval_cuda_projection_site,
    project_columns,
    resolve_cuda_site_index,
)

wp.set_module_options({"enable_backward": False})


@wp.struct
class MotionGroup:
    """Independent local motion work shared by dense and recursive layouts.

    Attributes:
        operands: Packed physical parameters and state.
        configuration_offset: Start of the velocity aligned coordinates.
        num_dofs: Number of velocity coordinates in each world.
        motion: Strain basis and local increment buffers.
        valid: Per-increment validity flags.
        has_fixed_transforms: Inherit parent columns at fixed transforms in the recursive pass.
        compute_rates: Include velocity and bias terms.
        compute_deviation: Include endpoint strain for passive forces.
        dt: Duration for the implicit material correction, zero for explicit forces.
        strain_column_ranges: Node, component and half-open range of active columns.
        strain_column_indices: Contributing columns in coefficient order.
        component_slots: Packed slot per node and component, or -1 for reference strain.
        contractions: Strain pairs with optional rates and endpoint deviation per slot.
    """

    operands: wp.array2d[wp.float64]
    configuration_offset: int
    num_dofs: int
    motion: MotionWorkspace
    valid: wp.array2d[int]
    has_fixed_transforms: bool
    compute_rates: bool
    compute_deviation: bool
    dt: wp.float64
    strain_column_ranges: wp.array[wp.vec4i]
    strain_column_indices: wp.array[int]
    component_slots: wp.array2d[int]
    contractions: wp.array3d[wp.float64]


@wp.struct
class AssemblyGroup:
    """Device views for one model in a packed launch.

    Attributes:
        operands: Parameters and state owned by the group's workspace.
        configuration_offset: Velocity aligned configuration offset.
        num_dofs: Generalized velocity width for this model.
        motion: Composed frames and velocity columns.
        dynamics: Physical descriptors and term buffers.
        sites: Independent projection destinations.
        valid: Validity per motion increment.
        status: Diagnostic codes per world.
        result: Output terms or accelerations.
        lanes: Cooperative solve width per world.
        site_columns: Active site and velocity pairs for sparse paths.
        bodies: Mass properties evaluated once per site and world.
        stress: Material stress at each site.
        weights: Physical quadrature weights.
        component_slots: Packed slot per node and component, or -1 when inactive.
        contractions: Strain pairs with optional rates and endpoint deviation.
    """

    operands: wp.array2d[wp.float64]
    configuration_offset: int
    num_dofs: int
    motion: MotionWorkspace
    dynamics: DynamicsWorkspace
    sites: CudaSiteContributions
    valid: wp.array2d[int]
    status: wp.array[int]
    result: wp.array2d[wp.float64]
    lanes: int
    site_columns: wp.array[wp.vec2i]
    bodies: wp.array2d[MassProperties]
    stress: wp.array2d[Vec6d]
    weights: wp.array2d[wp.float64]
    component_slots: wp.array2d[int]
    contractions: wp.array3d[wp.float64]


@wp.kernel
def project_groups_cuda_kernel(
    assembly_groups: wp.array[AssemblyGroup], work_ends: wp.array[int]
) -> None:
    """Project one mass sample per thread across all selected models.

    Args:
        assembly_groups: Device descriptors in model order.
        work_ends: Inclusive last projection index per model.

    Returns:
        None. Write each contribution in its owning model's workspace.
    """
    index, local = locate_work(work_ends, wp.tid())
    group = assembly_groups[index]
    count = group.operands.shape[0]
    site = local // count
    world = local % count
    physical = resolve_cuda_site_index(group.dynamics, site)
    group.motion.strain_basis.component_slots = group.component_slots
    group.motion.strain_basis.contractions = group.contractions
    body, stress, weight = eval_cuda_projection_site(
        group.dynamics,
        group.motion,
        group.operands,
        world,
        group.configuration_offset,
        group.num_dofs,
        physical,
    )
    group.sites.loads[site, world, group.sites.loads.shape[2] - 1] = body.mass
    if body.mass < wp.float64(0.0):
        validate_term(group.sites, world, wp.float64(wp.nan))
    if group.sites.planar_inertia.shape[0] > 0:
        group.sites.planar_inertia[site, world] = body.inertia_com[2, 2]
    group.bodies[site, world] = body
    group.stress[site, world] = stress
    group.weights[site, world] = weight


@wp.kernel
def project_columns_groups_cuda_kernel(
    assembly_groups: wp.array[AssemblyGroup], work_ends: wp.array[int]
) -> None:
    """Project each site across independent motion columns.

    Args:
        assembly_groups: Dense assembly descriptors.
        work_ends: Inclusive column work limits.

    Returns:
        None. One thread owns each site, column and world.
    """
    index, local = locate_work(work_ends, wp.tid())
    group = assembly_groups[index]
    count = group.operands.shape[0]
    site = local // count // group.num_dofs
    column = (local // count) % group.num_dofs
    if group.site_columns.shape[0] > 0:
        pair = group.site_columns[local // count]
        site = pair[0]
        column = pair[1]
    world = local % count
    project_columns(
        site,
        world,
        group.operands,
        group.num_dofs,
        group.motion,
        group.dynamics,
        group.sites,
        resolve_cuda_site_index(group.dynamics, site),
        group.bodies[site, world],
        group.stress[site, world],
        group.weights[site, world],
        column,
        column + 1,
    )


@wp.kernel(enable_backward=False, module="unique")
def contract_strain_components_cuda_kernel(
    motion_groups: wp.array[MotionGroup], work_ends: wp.array[int]
) -> None:
    """Contract tabulated modes in their original order within each component.

    Args:
        motion_groups: Packed layouts with sampled strain.
        work_ends: Inclusive end of component work for each layout.

    Returns:
        None. Store Magnus samples and the rates and deviations requested.
    """
    index, local = locate_work(work_ends, wp.tid())
    group = motion_groups[index]
    count = group.operands.shape[0]
    world = local % count
    slot = local // count
    span = group.strain_column_ranges[slot]
    node = span[0]
    component = span[1]
    steps = group.motion.steps
    start = int(steps[node, traversal.SAMPLE_START])
    basis = group.motion.strain_basis
    field = int(steps[node, traversal.FIELD])
    length = group.operands[world, field]
    shift = start - int(steps[node, traversal.START])
    row = world % basis.samples.shape[0]
    left = group.operands[world, field + 1 + component]
    right = left
    left_rate = wp.float64(0.0)
    right_rate = wp.float64(0.0)
    deviation = wp.float64(0.0)
    for i in range(span[2], span[3]):
        column = group.strain_column_indices[i]
        a = basis.samples[row, column + shift, traversal.LEFT]
        b = basis.samples[row, column + shift, traversal.RIGHT]
        normalize = component < 3 and steps[node, traversal.NORMALIZE] != wp.float64(
            0.0
        )
        if normalize:
            a = a / length
            b = b / length
        q = group.operands[world, group.configuration_offset + column]
        left += a * q
        right += b * q
        if group.compute_rates:
            v = group.operands[
                world, group.configuration_offset + group.num_dofs + column
            ]
            left_rate += a * v
            right_rate += b * v
            if group.dt > wp.float64(0.0):
                q += group.dt * v
        if group.compute_deviation:
            endpoint = basis.samples[row, column + shift, traversal.END]
            if normalize:
                endpoint = endpoint / length
            deviation += endpoint * q
    group.contractions[slot, 0, world] = left
    group.contractions[slot, 1, world] = right
    if group.compute_rates:
        group.contractions[slot, 2, world] = left_rate
        group.contractions[slot, 3, world] = right_rate
    if group.compute_deviation:
        group.contractions[slot, 4, world] = deviation


@wp.kernel
def assemble_groups_cuda_kernel(
    assembly_groups: wp.array[AssemblyGroup], work_ends: wp.array[int]
) -> None:
    """Reduce independent entries in each model's original site order.

    Args:
        assembly_groups: Device descriptors in model order.
        work_ends: Inclusive last reduction index per model.

    Returns:
        None. Write the requested columns in each model's term buffer.
    """
    index, local = locate_work(work_ends, wp.tid())
    group = assembly_groups[index]
    count = group.operands.shape[0]
    assemble_tile_or_force(
        local // count,
        local % count,
        group.num_dofs,
        group.sites,
        group.dynamics,
    )


@wp.kernel
def evaluate_increments_groups_cuda_kernel(
    motion_groups: wp.array[MotionGroup], work_ends: wp.array[int]
) -> None:
    """Evaluate local poses and rates across layouts.

    Args:
        motion_groups: Device workspaces in layout order.
        work_ends: Inclusive final thread index per layout.

    Returns:
        None. Write results in local world order.
    """
    index, local = locate_work(work_ends, wp.tid())
    group = motion_groups[index]
    count = group.operands.shape[0]
    group.motion.strain_basis.component_slots = group.component_slots
    group.motion.strain_basis.contractions = group.contractions
    evaluate_increment_cuda(
        local // count,
        local % count,
        group.operands,
        group.configuration_offset,
        group.num_dofs,
        group.motion,
        group.compute_rates,
        group.valid,
    )


@wp.kernel
def compose_poses_groups_cuda_kernel(
    assembly_groups: wp.array[AssemblyGroup], work_ends: wp.array[int]
) -> None:
    """Compose one world per thread across layouts.

    Args:
        assembly_groups: Device workspaces in layout order.
        work_ends: Inclusive final thread index per layout.

    Returns:
        None. Write results in local world order.
    """
    index, local = locate_work(work_ends, wp.tid())
    group = assembly_groups[index]
    compose_motion_cuda(
        local,
        group.operands,
        group.configuration_offset,
        group.num_dofs,
        group.motion,
        group.dynamics,
        group.valid,
        group.status,
    )


@wp.kernel
def compose_columns_groups_cuda_kernel(
    assembly_groups: wp.array[AssemblyGroup], work_ends: wp.array[int]
) -> None:
    """Transport one velocity column per thread across layouts.

    Args:
        assembly_groups: Device workspaces in layout order.
        work_ends: Inclusive final thread index per layout.

    Returns:
        None. Write results in local world order.
    """
    index, local = locate_work(work_ends, wp.tid())
    group = assembly_groups[index]
    compose_motion_column_cuda(
        local // group.num_dofs, local % group.num_dofs, group.motion
    )


@wp.kernel
def compose_terminal_groups_cuda_kernel(
    assembly_groups: wp.array[AssemblyGroup], work_ends: wp.array[int]
) -> None:
    """Compose independent terminal motion across dense layouts.

    Args:
        assembly_groups: Device descriptors in layout order.
        work_ends: Inclusive final work item per layout.

    Returns:
        None. Finish every childless motion before projection.
    """
    index, local = locate_work(work_ends, wp.tid())
    group = assembly_groups[index]
    count = group.valid.shape[1]
    component = local // count
    compose_terminal_motion_cuda(
        group.motion,
        local % count,
        component // (group.num_dofs + 1),
        component % (group.num_dofs + 1),
        not group.dynamics.inertia_only and not group.dynamics.gravity_only,
    )


@wp.kernel
def solve_dense_groups_cuda_kernel(
    assembly_groups: wp.array[AssemblyGroup], work_ends: wp.array[int]
) -> None:
    """Factor local systems within aligned cooperative assembly_groups.

    Args:
        assembly_groups: Device workspaces in layout order.
        work_ends: Inclusive final thread index per layout.

    Returns:
        None. Write results in local world order.
    """
    index, local = locate_work(work_ends, wp.tid())
    group = assembly_groups[index]
    world = local // group.lanes
    if world < group.operands.shape[0]:
        factor_dense_cuda(
            world,
            group.operands,
            group.configuration_offset,
            group.num_dofs,
            group.lanes,
            group.dynamics.terms,
            group.dynamics.inertia_only,
            group.sites.loads,
            group.result,
            group.status,
        )


@wp.kernel(enable_backward=False, module="unique")
def evaluate_groups_columns_cuda_kernel(
    motion_groups: wp.array[MotionGroup], work_ends: wp.array[int]
) -> None:
    """Evaluate variable strain directions across packed motion groups.

    Args:
        motion_groups: Packed layouts.
        work_ends: Inclusive final worker per layout.

    Returns:
        None. Write one local column per worker.
    """
    index, local = locate_work(work_ends, wp.tid())
    row = motion_groups[index]
    count = row.operands.shape[0]
    evaluate_strain_column_cuda(row.motion, row.operands, local // count, local % count)


@wp.kernel
def compose_group_columns_cuda_kernel(
    motion_groups: wp.array[MotionGroup], work_ends: wp.array[int]
) -> None:
    """Transport independent planar and spatial columns across layouts.

    Args:
        motion_groups: Block poses and velocity columns in layout order.
        work_ends: Inclusive last column and world pair for each layout.

    Returns:
        None. Write composed columns before projecting mass sites.
    """
    index, local = locate_work(work_ends, wp.tid())
    group = motion_groups[index]
    count = group.operands.shape[0]
    compose_block_column(
        group.motion, local % count, local // count, group.has_fixed_transforms
    )
