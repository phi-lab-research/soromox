# ruff: noqa: UP018
"""Mass site contributions shared by dense and recursive CUDA assembly."""

import warp as wp

from .....mechanics import layout, traversal
from ....math.spatial import Vec6d, angular_part, linear_part
from ...assembly import (
    DynamicsWorkspace,
    MassProperties,
    eval_mass_site,
    has_projection,
    planar_point_dynamics,
    point_dynamics,
)
from ...motion import MotionWorkspace, load_column, point_column
from ...strain_basis import strain_basis_column
from .motion import propagate_planar_node

wp.set_module_options({"enable_backward": False})


@wp.func
def resolve_cuda_site_index(
    dynamics_workspace: DynamicsWorkspace, projected_site: int
) -> int:
    """Resolve a projected row in the original quadrature table.

    Args:
        dynamics_workspace: Projection layout for this model group.
        projected_site: Compact row after rigid aggregation.

    Returns:
        Original site index, using the first sample for a rigid link.
    """
    if dynamics_workspace.active_site_indices.shape[0] > 0:
        return dynamics_workspace.active_site_indices[projected_site]
    return projected_site


@wp.func
def eval_cuda_projection_site(
    dynamics_workspace: DynamicsWorkspace,
    motion_workspace: MotionWorkspace,
    packed_params: wp.array2d[wp.float64],
    world: int,
    configuration_offset: int,
    num_dofs: int,
    site: int,
) -> tuple[MassProperties, Vec6d, wp.float64]:
    """Read a cached rigid inertia or evaluate an independent mass site.

    Args:
        dynamics_workspace: Mass table and current rigid inertias.
        motion_workspace: Motion nodes and strain basis.
        packed_params: Physical parameters and state.
        world: Local world index.
        configuration_offset: Velocity aligned configuration start.
        num_dofs: Velocity width.
        site: Physical site index.

    Returns:
        Local mass properties, stress and material integration weight.
        Rigid aggregates have zero stress and weight.
    """
    if dynamics_workspace.rigid_group_sizes[site] > 0:
        return dynamics_workspace.masses[world, site], Vec6d(), wp.float64(0.0)
    return eval_mass_site(
        dynamics_workspace,
        motion_workspace,
        packed_params,
        world,
        configuration_offset,
        num_dofs,
        site,
    )


@wp.struct
class CudaSiteContributions:
    """Per site and world, store point columns, angular momenta and loads.

    The final column of loads stores mass. A negative mass flags failure.
    Inertia queries need only this column. A force query stores its vector
    before the mass. Full assembly stores Coriolis, gravity and passive forces
    in that order. Adjacent worlds are contiguous in all three arrays.

    Attributes:
        columns: Point motion by site, world and velocity, omitted for force queries.
        planar_columns: Angular z and linear xy point velocities for planar sites.
        planar_inertia: Moment of inertia about each center around z.
        moments: Inertia times each angular column, omitted for force queries.
        site_ranges: First site, count and lookup offset per tile row or lower triangle tile.
        site_indices: Ordered common descendants for tiles with gaps.
        validation_codes: Optional diagnostics for packed terms.
        single_precision: Check that values fit in the destination precision.
        loads: Per-site effort contributions and mass in kilograms.
    """

    columns: wp.array3d[Vec6d]
    planar_columns: wp.array3d[wp.vec3d]
    planar_inertia: wp.array2d[wp.float64]
    moments: wp.array3d[wp.vec3d]
    site_ranges: wp.array[wp.vec3i]
    site_indices: wp.array[int]
    loads: wp.array3d[wp.float64]
    validation_codes: wp.array[int]
    single_precision: bool


@wp.func
def project_site(
    site: int,
    world: int,
    packed_params: wp.array2d[wp.float64],
    configuration_offset: int,
    num_dofs: int,
    motion_workspace: MotionWorkspace,
    dynamics_workspace: DynamicsWorkspace,
    sites: CudaSiteContributions,
) -> None:
    """Project each quadrature sample or attached mass independently.

    Launch (sites, worlds) threads after motion composition. Each thread
    owns one site and world pair in the projection buffers.

    Args:
        site: Local work index.
        world: Row within this model.
        packed_params: Packed group inputs.
        configuration_offset: Configuration start adjusted for floating coordinates.
        num_dofs: Generalized velocity width.
        motion_workspace: Composed poses and columns at material points.
        dynamics_workspace: Material, geometry and mass descriptors.
        sites: Private contributions indexed by site and group row.

    Returns:
        None. Overwrite all contributions, including inactive passive entries.
    """
    physical_site = resolve_cuda_site_index(dynamics_workspace, site)
    body, stress, ds = eval_cuda_projection_site(
        dynamics_workspace,
        motion_workspace,
        packed_params,
        world,
        configuration_offset,
        num_dofs,
        physical_site,
    )
    sites.loads[site, world, sites.loads.shape[2] - 1] = body.mass
    if sites.planar_inertia.shape[0] > 0 and not has_projection(
        dynamics_workspace, world
    ):
        sites.planar_inertia[site, world] = body.inertia_com[2, 2]
    project_columns(
        site,
        world,
        packed_params,
        num_dofs,
        motion_workspace,
        dynamics_workspace,
        sites,
        physical_site,
        body,
        stress,
        ds,
        0,
        num_dofs,
    )


@wp.func
def project_strain_force(
    motion: MotionWorkspace,
    packed_params: wp.array2d[wp.float64],
    world: int,
    node: int,
    coordinate: int,
    fraction: wp.float64,
    stress: Vec6d,
    ds: wp.float64,
) -> wp.float64:
    """Project the material wrench onto a strain coordinate at one mass site.

    Args:
        motion: Traversal and strain basis.
        packed_params: Physical fields for all worlds.
        world: Local world index.
        node: Material node at the sample.
        coordinate: Generalized velocity column.
        fraction: Normalized material abscissa.
        stress: Material wrench per unit length.
        ds: Quadrature weight in length units.

    Returns:
        Contribution to the passive force.
    """
    column = strain_basis_column(
        motion.steps,
        motion.strain_basis,
        world,
        packed_params[world, int(motion.steps[node, traversal.FIELD])],
        node,
        coordinate,
        fraction,
        traversal.END,
    )
    return ds * wp.dot(column, stress)


@wp.func
def project_columns(
    site: int,
    world: int,
    packed_params: wp.array2d[wp.float64],
    num_dofs: int,
    motion_workspace: MotionWorkspace,
    dynamics_workspace: DynamicsWorkspace,
    sites: CudaSiteContributions,
    physical_site: int,
    body: MassProperties,
    stress: Vec6d,
    ds: wp.float64,
    begin: int,
    end: int,
) -> None:
    """Project a disjoint interval of generalized velocities at one site.

    Args:
        site: Packed site row.
        world: Local world.
        packed_params: Physical fields and state.
        num_dofs: Velocity width.
        motion_workspace: Motion at this configuration.
        dynamics_workspace: Mechanics and quadrature tables.
        sites: Per-site contributions.
        physical_site: Original row before rigid aggregation.
        body: Site mass and inertia.
        stress: Material wrench density.
        ds: Integration weight.
        begin: First owned column.
        end: Exclusive column limit.

    Returns:
        None. Write only the owned columns.
    """
    node = motion_workspace.targets[physical_site]
    gravity = wp.vec3d(
        packed_params[world, 0], packed_params[world, 1], packed_params[world, 2]
    )
    reuse = has_projection(dynamics_workspace, world)
    if motion_workspace.planar_columns.shape[0] > 0:
        center, bias = planar_point_dynamics(
            motion_workspace,
            world,
            node,
            body,
            not dynamics_workspace.inertia_only and not dynamics_workspace.gravity_only,
        )
        for dof in range(begin, end):
            velocity = point_column(
                motion_workspace.planar_columns[world, node, dof], center
            )
            if not dynamics_workspace.force_only and not reuse:
                sites.planar_columns[site, world, dof] = velocity
            if dynamics_workspace.inertia_only:
                continue
            weight = -body.mass * (velocity[1] * gravity[0] + velocity[2] * gravity[1])
            sites.loads[site, world, dof] = wp.where(
                dynamics_workspace.gravity_only, weight, wp.dot(velocity, bias)
            )
            if not dynamics_workspace.force_only:
                sites.loads[site, world, num_dofs + dof] = weight
                sites.loads[site, world, 2 * num_dofs + dof] = wp.float64(0.0)
    else:
        position, tensor, acceleration, moment = point_dynamics(
            dynamics_workspace,
            motion_workspace,
            world,
            node,
            body,
            not dynamics_workspace.inertia_only and not dynamics_workspace.gravity_only,
        )
        for j in range(begin, end):
            column = point_column(
                load_column(motion_workspace, world, node, j), position
            )
            angular = angular_part(column)
            linear = linear_part(column)
            if dynamics_workspace.force_only:
                effort = -body.mass * wp.dot(linear, gravity)
                if not dynamics_workspace.gravity_only:
                    effort = body.mass * wp.dot(linear, acceleration) + wp.dot(
                        angular, moment
                    )
                sites.loads[site, world, j] = effort
                continue
            if not reuse:
                sites.columns[site, world, j] = column
                sites.moments[site, world, j] = tensor * angular
            if dynamics_workspace.inertia_only:
                continue
            sites.loads[site, world, j] = body.mass * wp.dot(
                linear, acceleration
            ) + wp.dot(angular, moment)
            sites.loads[site, world, num_dofs + j] = -body.mass * wp.dot(
                linear, gravity
            )
            sites.loads[site, world, 2 * num_dofs + j] = wp.float64(0.0)
    if ds != wp.float64(0.0):
        first = int(motion_workspace.steps[node, traversal.START])
        stop = int(motion_workspace.steps[node, traversal.STOP])
        fraction = dynamics_workspace.mass_sites[physical_site, layout.FRACTION]
        for j in range(wp.max(first, begin), wp.min(stop, end)):
            sites.loads[site, world, 2 * num_dofs + j] = project_strain_force(
                motion_workspace, packed_params, world, node, j, fraction, stress, ds
            )


@wp.kernel
def project_sites_cuda_kernel(
    packed_params: wp.array2d[wp.float64],
    configuration_offset: int,
    num_dofs: int,
    motion_workspace: MotionWorkspace,
    dynamics_workspace: DynamicsWorkspace,
    sites: CudaSiteContributions,
) -> None:
    """Project each quadrature sample or attached mass independently.

    Launch (sites, worlds) threads after motion composition. Each thread
    owns one site and world pair in the projection buffers.

    Args:
        packed_params: Packed group inputs.
        configuration_offset: Configuration start adjusted for floating coordinates.
        num_dofs: Generalized velocity width.
        motion_workspace: Composed poses and columns at material points.
        dynamics_workspace: Material, geometry and mass descriptors.
        sites: Private contributions indexed by site and group row.

    Returns:
        None. Overwrite all contributions, including inactive passive entries.
    """
    site, world = wp.tid()
    project_site(
        site,
        world,
        packed_params,
        configuration_offset,
        num_dofs,
        motion_workspace,
        dynamics_workspace,
        sites,
    )


@wp.kernel
def project_planar_leaves_cuda_kernel(
    packed_params: wp.array2d[wp.float64],
    configuration_offset: int,
    num_dofs: int,
    motion: MotionWorkspace,
    dynamics: DynamicsWorkspace,
    sites: CudaSiteContributions,
) -> None:
    """Compute a terminal motion and its inertia and force contributions.

    Args:
        packed_params: Physical inputs and state for each world.
        configuration_offset: First configuration column.
        num_dofs: Number of velocity columns.
        motion: Planar motion buffers with completed parent nodes.
        dynamics: Material and mass descriptors.
        sites: Private columns and loads for the shared assembly kernel.

    Returns:
        None. Flag invalid motion through the mass validation field.
    """
    site, world = wp.tid()
    valid = propagate_planar_node(
        packed_params,
        configuration_offset,
        num_dofs,
        motion,
        world,
        motion.targets[site],
    )
    project_site(
        site,
        world,
        packed_params,
        configuration_offset,
        num_dofs,
        motion,
        dynamics,
        sites,
    )
    if not valid:
        sites.loads[site, world, sites.loads.shape[2] - 1] = wp.float64(-1.0)
