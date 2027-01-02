"""Deterministic assembly across quadrature and attachment sites."""

from typing import Any

import warp as wp

from .....status import StatusCode
from ....math.spatial import Vec6d, angular_part, linear_part
from ...assembly import DynamicsWorkspace, has_coordinate_terms, has_projection
from .projection import CudaSiteContributions

wp.set_module_options({"enable_backward": False})


_INVALID_INPUT = wp.constant(int(StatusCode.INVALID_INPUT))


@wp.func
def validate_term(sites: CudaSiteContributions, world: int, value: wp.float64) -> None:
    """Record failures at the producing thread before packed export.

    Args:
        sites: Optional local diagnostics and destination precision.
        world: World in this model.
        value: Completed inertia or force entry.

    Returns:
        None. Only failing writers update status.
    """
    if sites.validation_codes.shape[0] > 0 and (
        not wp.isfinite(value)
        or (sites.single_precision and not wp.isfinite(wp.float32(value)))
    ):
        wp.atomic_max(sites.validation_codes, world, _INVALID_INPUT)


@wp.func
def material_inertia_entry(
    dynamics_workspace: DynamicsWorkspace, world: int, row: int, column: int
) -> wp.float64:
    """Reuse the material contribution to one effective inertia entry.

    The unique owner of the lower triangle entry refreshes it after site
    projection. Physical inertia queries have no correction rows.

    Args:
        dynamics_workspace: Projection and integrator specific cache.
        world: Local world row.
        row: Generalized velocity row.
        column: Generalized velocity column at or below the diagonal.

    Returns:
        Time step squared times the summed projected material stiffness.
    """
    if (
        dynamics_workspace.inertia_only
        or dynamics_workspace.dt <= wp.float64(0.0)
        or dynamics_workspace.material_correction_rows.shape[0] == 0
    ):
        return wp.float64(0.0)
    bounds = dynamics_workspace.material_correction_rows[row]
    if column < bounds[0]:
        return wp.float64(0.0)
    index = bounds[1] + column - bounds[0]
    if dynamics_workspace.refresh_material_corrections[world] == 0:
        return dynamics_workspace.material_inertia_corrections[index, world]
    value = wp.float64(0.0)
    for source in range(bounds[2], bounds[3]):
        site = dynamics_workspace.material_correction_sites[source]
        strain = dynamics_workspace.site_stiffness_ranges[site]
        if column >= strain[0]:
            local_row = row - strain[0]
            slot = strain[2] + local_row * (local_row + 1) // 2 + column - strain[0]
            value += dynamics_workspace.site_inertia_corrections[slot, world]
    dynamics_workspace.material_inertia_corrections[index, world] = value
    return value


@wp.func
def _initial_inertia_entry(
    dynamics_workspace: DynamicsWorkspace,
    world: int,
    num_dofs: int,
    row: int,
    column: int,
    has_cached_projection: bool,
) -> wp.float64:
    """Compute the initial inertia matrix entry before accumulating mass sites.

    Args:
        dynamics_workspace: Armature, material corrections and projected inertia.
        world: Model row.
        num_dofs: Number of generalized velocities.
        row: Row in the generalized inertia matrix.
        column: Column in the generalized inertia matrix.
        has_cached_projection: Whether the physical inertia has already been assembled.

    Returns:
        Initial value, or zero for a masked entry.
    """
    if row >= num_dofs or column > row:
        return wp.float64(0.0)
    index = row * num_dofs + column
    value = wp.float64(0.0)
    if has_coordinate_terms(dynamics_workspace):
        value = dynamics_workspace.terms[world, index]
    value += material_inertia_entry(dynamics_workspace, world, row, column)
    if has_cached_projection:
        value += dynamics_workspace.projected_matrix[world, index]
    return value


@wp.func
def _store_inertia_entry(
    dynamics_workspace: DynamicsWorkspace,
    world: int,
    num_dofs: int,
    row: int,
    column: int,
    value: wp.float64,
    sites: CudaSiteContributions,
) -> None:
    """Store one inertia matrix entry and its symmetric counterpart.

    Args:
        dynamics_workspace: Matrix workspace and optional projection cache.
        world: Model row.
        num_dofs: Number of generalized velocities.
        row: Row in the generalized inertia matrix.
        column: Column in the generalized inertia matrix.
        value: Final generalized inertia entry.
        sites: Optional packed result diagnostics.

    Returns:
        None. Mask the upper triangle and the last partial tile.
    """
    if row >= num_dofs or column > row:
        return
    validate_term(sites, world, value)
    index = row * num_dofs + column
    if (
        dynamics_workspace.inertia_only
        and dynamics_workspace.projected_matrix.shape[0] > 0
    ):
        dynamics_workspace.projected_matrix[world, index] = value
    if row != column:
        dynamics_workspace.terms[world, column * num_dofs + row] = value
    dynamics_workspace.terms[world, index] = value


@wp.func
def _planar_inertia_contribution(
    a: wp.vec3d, b: wp.vec3d, inertia: wp.float64, mass: wp.float64
) -> wp.float64:
    """Contract two planar point columns against the site inertia.

    Args:
        a: Row velocity.
        b: Column velocity.
        inertia: Moment about the z axis through the center.
        mass: Site mass.

    Returns:
        Entry of the generalized inertia.
    """
    return mass * (a[1] * b[1] + a[2] * b[2]) + a[0] * inertia * b[0]


@wp.func
def _site_inertia_contribution(
    first: Vec6d, second: Vec6d, moment: wp.vec3d, mass: wp.float64
) -> wp.float64:
    """Contract the translational and angular terms in the original order.

    Args:
        first: Site velocity induced by the row coordinate.
        second: Site velocity induced by the column coordinate.
        moment: Inertia applied to the second angular velocity.
        mass: Quadrature or attachment mass.

    Returns:
        One site's contribution to the generalized inertia.
    """
    return mass * wp.dot(linear_part(first), linear_part(second)) + wp.dot(
        angular_part(first), moment
    )


@wp.func
def assemble_tile_or_force(
    index: int,
    world: int,
    num_dofs: int,
    sites: CudaSiteContributions,
    dynamics_workspace: DynamicsWorkspace,
) -> None:
    """Assemble one 2 by 2 inertia tile or one generalized force entry.

    Launch (inertia tiles plus load entries, worlds) threads after projection. Only the lower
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
    side = (num_dofs + 1) // 2
    tile_count = side * (side + 1) // 2
    if dynamics_workspace.force_only or index >= tile_count:
        load = index
        offset = index
        value = wp.float64(0.0)
        if not dynamics_workspace.force_only:
            load = index - tile_count
            offset = num_dofs * num_dofs + load
            if has_coordinate_terms(dynamics_workspace):
                value = terms[world, offset]
        for site in range(sites.loads.shape[0]):
            value += sites.loads[site, world, load]
        validate_term(sites, world, value)
        terms[world, offset] = value
        return
    # Pair the shortest and longest rows, then the second shortest and
    # second longest. Every pair contains exactly side + 1 tiles.
    tile_row = index // (side + 1)
    tile_column = index % (side + 1)
    if tile_column > tile_row:
        tile_row = side - 1 - tile_row
        tile_column = side - tile_column
    row = 2 * tile_row
    column = 2 * tile_column
    has_cached_projection = has_projection(dynamics_workspace, world)
    inertia_00 = _initial_inertia_entry(
        dynamics_workspace, world, num_dofs, row, column, has_cached_projection
    )
    inertia_01 = _initial_inertia_entry(
        dynamics_workspace, world, num_dofs, row, column + 1, has_cached_projection
    )
    inertia_10 = _initial_inertia_entry(
        dynamics_workspace, world, num_dofs, row + 1, column, has_cached_projection
    )
    inertia_11 = _initial_inertia_entry(
        dynamics_workspace, world, num_dofs, row + 1, column + 1, has_cached_projection
    )
    if not has_cached_projection:
        # Duplicate the last read on odd edges. Only valid entries are stored.
        next_row = wp.min(row + 1, num_dofs - 1)
        next_column = wp.min(column + 1, num_dofs - 1)
        range_index = tile_row
        if sites.site_ranges.shape[0] != side:
            range_index = tile_row * (tile_row + 1) // 2 + tile_column
        bounds = sites.site_ranges[range_index]
        for local in range(bounds[1]):
            site = bounds[0] + local
            if bounds[2] >= 0:
                site = sites.site_indices[bounds[2] + local]
            mass = sites.loads[site, world, sites.loads.shape[2] - 1]
            if sites.planar_columns.shape[0] > 0:
                a = sites.planar_columns[site, world, row]
                b = sites.planar_columns[site, world, next_row]
                c = sites.planar_columns[site, world, column]
                d = sites.planar_columns[site, world, next_column]
                izz = sites.planar_inertia[site, world]
                inertia_00 += _planar_inertia_contribution(a, c, izz, mass)
                inertia_01 += _planar_inertia_contribution(a, d, izz, mass)
                inertia_10 += _planar_inertia_contribution(b, c, izz, mass)
                inertia_11 += _planar_inertia_contribution(b, d, izz, mass)
                continue
            first = sites.columns[site, world, row]
            second = sites.columns[site, world, next_row]
            left = sites.columns[site, world, column]
            right = sites.columns[site, world, next_column]
            left_moment = sites.moments[site, world, column]
            right_moment = sites.moments[site, world, next_column]
            inertia_00 += _site_inertia_contribution(first, left, left_moment, mass)
            inertia_01 += _site_inertia_contribution(first, right, right_moment, mass)
            inertia_10 += _site_inertia_contribution(second, left, left_moment, mass)
            inertia_11 += _site_inertia_contribution(second, right, right_moment, mass)
    _store_inertia_entry(
        dynamics_workspace, world, num_dofs, row, column, inertia_00, sites
    )
    _store_inertia_entry(
        dynamics_workspace, world, num_dofs, row, column + 1, inertia_01, sites
    )
    _store_inertia_entry(
        dynamics_workspace, world, num_dofs, row + 1, column, inertia_10, sites
    )
    _store_inertia_entry(
        dynamics_workspace, world, num_dofs, row + 1, column + 1, inertia_11, sites
    )


@wp.kernel
def assemble_terms_cuda_kernel(
    num_dofs: int,
    sites: CudaSiteContributions,
    dynamics_workspace: DynamicsWorkspace,
) -> None:
    """Assemble one 2 by 2 inertia tile or one generalized force entry.

    Launch (inertia tiles plus load entries, worlds) threads after projection. Only the lower
    triangle writers update symmetric entries. Each force has one writer.

    Args:
        num_dofs: Generalized velocity width.
        sites: Contributions in the same order as the fused traversal.
        dynamics_workspace: Armature, passive terms and optional site contributions to implicit inertia.

    Returns:
        None. Add site contributions in order and fill both matrix triangles.
    """
    index, world = wp.tid()
    assemble_tile_or_force(index, world, num_dofs, sites, dynamics_workspace)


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


@wp.kernel
def export_terms_cuda_kernel(
    terms: wp.array2d[wp.float64],
    loads: wp.array3d[wp.float64],
    world_ids: wp.array[int],
    status_codes: wp.array[int],
    global_status_codes: wp.array[int],
    primary: wp.array2d[Any],
    coriolis_force: wp.array2d[Any],
    gravity_force: wp.array2d[Any],
    passive_force: wp.array2d[Any],
) -> None:
    """Validate one world per warp and write into the four caller buffers.

    Args:
        terms: Packed double precision equations.
        loads: Site contributions with negative mass for invalid inputs.
        world_ids: Caller indices for this layout.
        status_codes: Motion and material diagnostics in local order.
        global_status_codes: Scratch codes in caller order.
        primary: Flattened inertia or the single requested term.
        coriolis_force: Velocity dependent force destination.
        gravity_force: Gravity compensation destination.
        passive_force: Passive load destination.

    Returns:
        None. Mask the entire result of any failed world.
    """
    index = wp.tid()
    world = index // 32
    lane = index % 32
    offset = primary.shape[1]
    status = status_codes[world]
    invalid = int(0)  # noqa: UP018
    for site in range(lane, loads.shape[0], 32):
        if loads[site, world, loads.shape[2] - 1] < wp.float64(0.0):
            invalid = 1
    # Cast each entry once on the way to its destination. Only failed
    # worlds need a second pass, with the same lane owning each entry.
    for j in range(lane, offset, 32):
        value = type(primary[world, 0])(terms[world, j])
        primary[world, j] = value
        if not wp.isfinite(value):
            invalid = 1
    width = coriolis_force.shape[1]
    if offset != terms.shape[1]:
        for j in range(lane, width, 32):
            bias = type(coriolis_force[world, 0])(terms[world, offset + j])
            gravity = type(gravity_force[world, 0])(terms[world, offset + width + j])
            passive = type(passive_force[world, 0])(
                terms[world, offset + 2 * width + j]
            )
            coriolis_force[world, j] = bias
            gravity_force[world, j] = gravity
            passive_force[world, j] = passive
            if not (
                wp.isfinite(bias) and wp.isfinite(gravity) and wp.isfinite(passive)
            ):
                invalid = 1
    if _any_invalid(invalid) != 0:
        status = _INVALID_INPUT
    if lane == 0:
        status_codes[world] = status
        global_status_codes[world_ids[world]] = status
    if status != 0:
        for j in range(lane, offset, 32):
            primary[world, j] = type(primary[world, 0])(wp.nan)
        if offset != terms.shape[1]:
            for j in range(lane, width, 32):
                coriolis_force[world, j] = type(coriolis_force[world, 0])(wp.nan)
                gravity_force[world, j] = type(gravity_force[world, 0])(wp.nan)
                passive_force[world, j] = type(passive_force[world, 0])(wp.nan)
