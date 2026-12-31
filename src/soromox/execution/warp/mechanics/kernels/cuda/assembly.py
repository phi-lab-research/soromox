"""Deterministic assembly across quadrature and attachment sites."""

import warp as wp

from .....status import StatusCode
from ....math.spatial import angular_part, linear_part
from ...assembly import DynamicsWorkspace, has_projection
from .projection import CudaSiteContributions

wp.set_module_options({"enable_backward": False})


@wp.func
def assemble_term(
    index: int,
    world: int,
    num_dofs: int,
    sites: CudaSiteContributions,
    dynamics_workspace: DynamicsWorkspace,
) -> None:
    """Assign one writer to each symmetric pair or generalized force entry.

    Launch (term columns, worlds) threads after projection. Only the lower
    triangle writers update symmetric entries. Each force has one writer.

    Args:
        index: Local work index.
        world: Row within this model.
        num_dofs: Generalized velocity width.
        sites: Contributions in the same order as the fused traversal.
        dynamics_workspace: Armature, passive terms and optional site contributions to implicit inertia.

    Returns:
        None. Add site contributions in order and fill both matrix triangles.
    """
    terms = dynamics_workspace.terms
    size = num_dofs * num_dofs
    if dynamics_workspace.force_only:
        load = wp.float64(0.0)
        for site in range(sites.loads.shape[0]):
            load += sites.loads[site, world, index]
        terms[world, index] = load
    elif index < size:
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
                mass = sites.loads[site, world, sites.loads.shape[2] - 1]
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
    assemble_term(index, world, num_dofs, sites, dynamics_workspace)


_INVALID_INPUT = wp.constant(int(StatusCode.INVALID_INPUT))


@wp.func_native("""
#ifdef __CUDA_ARCH__
return __any_sync(0xffffffffu, flag);
#else
return flag;
#endif
""")
def _any_invalid(flag: int) -> int:
    """Vote on invalid entries in one full CUDA warp.

    Args:
        flag: Whether this lane detected an invalid entry.

    Returns:
        Nonzero if any lane detected an error.
    """
    ...


@wp.func
def export_terms_cuda(
    index: int,
    terms: wp.array2d[wp.float64],
    loads: wp.array3d[wp.float64],
    result: wp.array2d[wp.float64],
    status_codes: wp.array[int],
) -> None:
    """Check assembled terms without factoring the physical inertia.

    Args:
        index: Flat lane index across worlds.
        terms: Assembled equations in generalized velocity order.
        loads: Contributions with a negative mass sentinel for invalid sites.
        result: Contiguous output rows for the selected query.
        status_codes: Motion and material diagnostics per world.

    Returns:
        None. Each warp masks all outputs of a failed world.
    """

    world = index // 32
    lane = index % 32
    status = status_codes[world]
    invalid = int(0)  # noqa: UP018
    for site in range(lane, loads.shape[0], 32):
        if loads[site, world, loads.shape[2] - 1] < wp.float64(0.0):
            invalid = 1
    for j in range(lane, result.shape[1], 32):
        if not wp.isfinite(terms[world, j]):
            invalid = 1
    if _any_invalid(invalid) != 0:
        status = _INVALID_INPUT
    if lane == 0:
        status_codes[world] = status
    for j in range(lane, result.shape[1], 32):
        result[world, j] = wp.where(status == 0, terms[world, j], wp.float64(wp.nan))


@wp.kernel
def export_terms_cuda_kernel(
    terms: wp.array2d[wp.float64],
    loads: wp.array3d[wp.float64],
    result: wp.array2d[wp.float64],
    status_codes: wp.array[int],
) -> None:
    """Check assembled terms without factoring the physical inertia.

    Args:
        terms: Assembled equations in generalized velocity order.
        loads: Contributions with a negative mass sentinel for invalid sites.
        result: Contiguous output rows for the selected query.
        status_codes: Motion and material diagnostics per world.

    Returns:
        None. Each warp masks all outputs of a failed world.
    """
    index = wp.tid()
    export_terms_cuda(index, terms, loads, result, status_codes)
