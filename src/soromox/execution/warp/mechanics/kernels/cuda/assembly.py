"""Deterministic assembly across quadrature and attachment sites."""

import warp as wp

from ....math.spatial import angular_part, linear_part
from ...assembly import DynamicsWorkspace, has_projection
from .projection import CudaSiteContributions

wp.set_module_options({"enable_backward": False})


@wp.kernel
def assemble_terms_cuda_kernel(
    num_dofs: int,
    sites: CudaSiteContributions,
    dynamics_workspace: DynamicsWorkspace,
) -> None:
    """Assign one writer to each symmetric pair or generalized force entry.

    Launch (term columns, worlds) threads after projection. Only the lower
    triangle writers update symmetric entries. Each force has one writer.

    Args:
        num_dofs: Generalized velocity width.
        sites: Contributions in the same order as the fused traversal.
        dynamics_workspace: Armature, passive terms and optional site contributions to implicit inertia.

    Returns:
        None. Add site contributions in order and fill both matrix triangles.
    """
    index, world = wp.tid()
    terms = dynamics_workspace.terms
    size = num_dofs * num_dofs
    if index < size:
        row = index // num_dofs
        column = index % num_dofs
        if row < column:
            return
        value = terms[world, index]
        for site in range(dynamics_workspace.site_stiffness_ranges.shape[0]):
            bounds = dynamics_workspace.site_stiffness_ranges[site]
            if column >= bounds[0] and row < bounds[1]:
                local_row = row - bounds[0]
                slot = bounds[2] + local_row * (local_row + 1) // 2 + column - bounds[0]
                value += dynamics_workspace.site_inertia_corrections[slot, world]
        if has_projection(dynamics_workspace, world):
            value += dynamics_workspace.projected_matrix[world, index]
        else:
            for site in range(sites.loads.shape[0]):
                first = sites.columns[site, world, row]
                second = sites.columns[site, world, column]
                mass = sites.loads[site, world, 3 * num_dofs]
                # Preserve the fused contraction order even on ill-conditioned rods.
                value += mass * wp.dot(
                    linear_part(first), linear_part(second)
                ) + wp.dot(angular_part(first), sites.moments[site, world, column])
        if (
            dynamics_workspace.inertia_only
            and dynamics_workspace.projected_matrix.shape[0] > 0
        ):
            dynamics_workspace.projected_matrix[world, index] = value
        if row != column:
            terms[world, column * num_dofs + row] = value
        terms[world, index] = value
    else:
        effort = terms[world, index]
        for site in range(sites.loads.shape[0]):
            effort += sites.loads[site, world, index - size]
        terms[world, index] = effort
