# ruff: noqa: UP018
"""Independent mass site contributions for dense forward dynamics."""

import warp as wp

from .....mechanics import layout, traversal
from ....math.spatial import Vec6d, angular_part, linear_part
from ...assembly import (
    DynamicsWorkspace,
    MassProperties,
    eval_mass_site,
    has_projection,
    point_dynamics,
)
from ...motion import MotionWorkspace, load_column, point_column
from ...strain_basis import strain_basis_column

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

    The last axis of loads holds Coriolis, gravity and passive efforts in
    velocity order, followed by one scalar mass. Negative mass flags failure.

    Attributes:
        columns: Angular and linear point columns per site, world and velocity.
        moments: Inertia times each angular column in world axes.
        loads: Per-site effort contributions and mass in kilograms.
    """

    columns: wp.array3d[Vec6d]
    moments: wp.array3d[wp.vec3d]
    loads: wp.array3d[wp.float64]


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
    sites.loads[site, world, 3 * num_dofs] = body.mass
    node = motion_workspace.targets[physical_site]
    position, tensor, acceleration, moment = point_dynamics(
        dynamics_workspace,
        motion_workspace,
        world,
        node,
        body,
        not dynamics_workspace.inertia_only,
    )
    gravity = wp.vec3d(
        packed_params[world, 0], packed_params[world, 1], packed_params[world, 2]
    )
    reuse = has_projection(dynamics_workspace, world)
    for j in range(num_dofs):
        column = point_column(load_column(motion_workspace, world, node, j), position)
        angular = angular_part(column)
        linear = linear_part(column)
        if not reuse:
            sites.columns[site, world, j] = column
            sites.moments[site, world, j] = tensor * angular
        if dynamics_workspace.inertia_only:
            continue
        sites.loads[site, world, j] = body.mass * wp.dot(linear, acceleration) + wp.dot(
            angular, moment
        )
        sites.loads[site, world, num_dofs + j] = -body.mass * wp.dot(linear, gravity)
        sites.loads[site, world, 2 * num_dofs + j] = wp.float64(0.0)
    if ds != wp.float64(0.0):
        first = int(motion_workspace.steps[node, traversal.START])
        stop = int(motion_workspace.steps[node, traversal.STOP])
        fraction = dynamics_workspace.mass_sites[physical_site, layout.FRACTION]
        for j in range(first, stop):
            strain_column = strain_basis_column(
                motion_workspace.steps,
                motion_workspace.strain_basis,
                world,
                packed_params[
                    world, int(motion_workspace.steps[node, traversal.FIELD])
                ],
                node,
                j,
                fraction,
                traversal.END,
            )
            sites.loads[site, world, 2 * num_dofs + j] = ds * wp.dot(
                strain_column, stress
            )
