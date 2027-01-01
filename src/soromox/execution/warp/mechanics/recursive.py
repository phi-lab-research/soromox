# ruff: noqa: UP018
"""Tree inertia products, inverse dynamics and direct block elimination."""

from typing import Any

import warp as wp

from ...mechanics import traversal
from ...mechanics.blocks import BlockSchedule
from ...status import OPERATION_IDS, StatusCode
from ..math.spatial import Mat6, Vec6d, angular_part, linear_part
from .assembly import (
    DynamicsWorkspace,
    eval_site_mass_properties,
    initialize_armature_and_passive_terms,
    match_projection,
    planar_point_dynamics,
    point_dynamics,
)
from .kinematics import active_columns, eval_frame_motion
from .mechanical_properties import update_cached_params
from .motion import (
    MotionWorkspace,
    block_columns,
    column_count,
    load_motion,
    point_column,
    spatial_vector,
    store_column,
)

wp.set_module_options({"enable_backward": False})
_PRODUCT = wp.constant(OPERATION_IDS["inertia_product"])
_INVALID = wp.constant(int(StatusCode.INVALID_INPUT))
_SINGULAR = wp.constant(int(StatusCode.SINGULAR))


@wp.func
def _project_generalized_effort(
    motion_workspace: MotionWorkspace,
    dynamics_workspace: DynamicsWorkspace,
    world: int,
    num_dofs: int,
    gravity: wp.vec3d,
    compute_compensation: bool,
) -> None:
    """Propagate accelerations outward and sum root reference point wrenches inward.

    Args:
        motion_workspace: World poses and relative motion columns.
        dynamics_workspace: Site inertias and work vectors laid out as passive, armature, direction, product.
        world: Local world row.
        num_dofs: Number of velocity coordinates.
        gravity: Gravitational acceleration.
        compute_compensation: Include velocity, gravity and constitutive compensation.

    Returns:
        None. Write the product into the final work vector.
    """
    dynamics_workspace.accelerations[world, 0] = Vec6d()
    dynamics_workspace.reactions[world, 0] = Vec6d()
    for j in range(num_dofs):
        value = (
            dynamics_workspace.terms[world, num_dofs + j]
            * dynamics_workspace.terms[world, 2 * num_dofs + j]
        )
        if compute_compensation:
            value += dynamics_workspace.terms[world, j]
        dynamics_workspace.terms[world, 3 * num_dofs + j] = value
    count = motion_workspace.steps.shape[0]
    for node in range(1, count):
        start, stop = active_columns(motion_workspace, node)
        parent = int(motion_workspace.steps[node, traversal.PARENT])
        spatial_acceleration = dynamics_workspace.accelerations[world, parent]
        for j in range(start, stop):
            spatial_acceleration += (
                motion_workspace.motion_columns[world, node, j - start]
                * dynamics_workspace.terms[world, 2 * num_dofs + j]
            )
        dynamics_workspace.accelerations[world, node] = spatial_acceleration
        dynamics_workspace.reactions[world, node] = Vec6d()
    for i in range(dynamics_workspace.mass_sites.shape[0]):
        if dynamics_workspace.rigid_group_sizes[i] < 0:
            continue
        node = motion_workspace.targets[i]
        motion = load_motion(motion_workspace, world, node)
        body = dynamics_workspace.masses[world, i]
        position = motion.position + motion.rotation * body.com
        tensor = motion.rotation * body.inertia_com * wp.transpose(motion.rotation)
        spatial_acceleration = dynamics_workspace.accelerations[world, node]
        spin = wp.vec3d()
        convective = wp.vec3d()
        if compute_compensation:
            spatial_acceleration += motion.bias_acceleration
            spin = angular_part(motion.velocity)
            convective = (
                wp.cross(spin, linear_part(point_column(motion.velocity, position)))
                - gravity
            )
        f = (
            linear_part(point_column(spatial_acceleration, position)) + convective
        ) * body.mass
        moment = (
            tensor * angular_part(spatial_acceleration)
            + wp.cross(spin, tensor * spin)
            + wp.cross(position, f)
        )
        dynamics_workspace.reactions[world, node] += spatial_vector(moment, f)
    for k in range(1, count):
        node = count - k
        start, stop = active_columns(motion_workspace, node)
        wrench = dynamics_workspace.reactions[world, node]
        for j in range(start, stop):
            dynamics_workspace.terms[world, 3 * num_dofs + j] += wp.dot(
                motion_workspace.motion_columns[world, node, j - start], wrench
            )
        parent = int(motion_workspace.steps[node, traversal.PARENT])
        dynamics_workspace.reactions[world, parent] += wrench


@wp.func
def _prepare_recursive_dynamics(
    packed_params: wp.array2d[wp.float64],
    configuration_offset: int,
    num_dofs: int,
    motion_workspace: MotionWorkspace,
    dynamics_workspace: DynamicsWorkspace,
    world: int,
    compute_bias_acceleration: bool,
    reuse_poses_and_columns: bool = False,
) -> int:
    """Refresh motion, material properties and loads for one world.

    Args:
        packed_params: Packed fields and operands.
        configuration_offset: Configuration offset.
        num_dofs: Velocity width.
        motion_workspace: Relative columns and motion buffers.
        dynamics_workspace: Joint and mass site buffers.
        world: Group row.
        compute_bias_acceleration: Include convective acceleration.
        reuse_poses_and_columns: Reuse the poses and accumulated columns of velocity projection.

    Returns:
        Input validity code before projection.
    """
    code = int(0)
    zero = wp.float64(0.0)
    if dynamics_workspace.projection_motion_codes.shape[0]:
        valid = dynamics_workspace.projection_motion_codes[world] == 0
    else:
        valid = eval_frame_motion(
            motion_workspace,
            packed_params,
            world,
            configuration_offset,
            num_dofs,
            True,
            compute_bias_acceleration,
            reuse_poses_and_columns,
        )
    if (
        not initialize_armature_and_passive_terms(
            dynamics_workspace, packed_params, world, configuration_offset, num_dofs
        )
        or not valid
    ):
        code = _INVALID
    for i in range(packed_params.shape[1]):
        if not wp.isfinite(packed_params[world, i]):
            code = _INVALID
    compute_rigid_inertia = update_cached_params(
        dynamics_workspace, packed_params, world
    )
    for i in range(dynamics_workspace.mass_sites.shape[0]):
        if dynamics_workspace.rigid_group_sizes[i] < 0:
            continue
        body = eval_site_mass_properties(
            dynamics_workspace,
            motion_workspace,
            packed_params,
            world,
            configuration_offset,
            num_dofs,
            i,
            compute_rigid_inertia,
        )
        if body.mass < zero:
            code = _INVALID
        dynamics_workspace.masses[world, i] = body
    return code


@wp.kernel
def generalized_effort_kernel(
    first_world: int,
    packed_params: wp.array2d[wp.float64],
    configuration_offset: int,
    num_dofs: int,
    motion_workspace: MotionWorkspace,
    dynamics_workspace: DynamicsWorkspace,
    operation_id: int,
    result: wp.array2d[wp.float64],
    status_codes: wp.array[int],
) -> None:
    """Apply the inertia operator or compute inverse dynamics.

    Launch one thread per world. Each thread owns the motion, reaction and
    solver scratch for its row until the result and status have been written.

    Args:
        first_world: First packed row assigned to this launch.
        packed_params: Packed physical fields, state and forcing.
        configuration_offset: Start of the velocity aligned configuration slice.
        num_dofs: Velocity width.
        motion_workspace: Kinematic traversal and relative column storage.
        dynamics_workspace: Mass descriptors and reusable scratch.
        operation_id: Requested inertia product or inverse dynamics.
        result: Output rows.
        status_codes: Per world failure codes.

    Returns:
        None. Record the generalized effort and validity.
    """
    world = first_world + wp.tid()
    code = _prepare_recursive_dynamics(
        packed_params,
        configuration_offset,
        num_dofs,
        motion_workspace,
        dynamics_workspace,
        world,
        operation_id != _PRODUCT,
    )
    gravity = wp.vec3d(
        packed_params[world, 0], packed_params[world, 1], packed_params[world, 2]
    )
    for j in range(num_dofs):
        dynamics_workspace.terms[world, 2 * num_dofs + j] = packed_params[
            world, configuration_offset + 2 * num_dofs + j
        ]
    _project_generalized_effort(
        motion_workspace,
        dynamics_workspace,
        world,
        num_dofs,
        gravity,
        operation_id != _PRODUCT,
    )
    for j in range(num_dofs):
        result[world, j] = dynamics_workspace.terms[world, 3 * num_dofs + j]
    for j in range(num_dofs):
        if code == 0 and not wp.isfinite(result[world, j]):
            code = _INVALID
    status_codes[world] = code
    if code != 0:
        for j in range(num_dofs):
            result[world, j] = wp.float64(wp.nan)


def _boundary_types(vector: type, matrix: type) -> tuple[Any, Any]:
    """Specialize the shared tree records for planar or spatial transport.

    Args:
        vector: Velocity and wrench type at a block entrance.
        matrix: Corresponding square inertia type.

    Returns:
        Warp struct types for the projection and factorization stages.
    """

    @wp.struct
    class BlockSiteContributions:
        """Store independent CUDA projections in local block coordinates.

        Attributes:
            ranges: Motion node, block width, column offset and triangle offset per site.
                A zero width marks a fixed site handled during initialization.
            active_columns: Site and local row for columns projected after the site pass.
            scratch_offsets: Inertia and wrench slot, material slot and first parent
                momentum column per site. Missing buffers use -1.
            stress: Material stress at the mass site.
            weights: Quadrature weight in length units.
            inertia: Spatial inertia about the root reference point shared by local columns.
            wrench: Applied wrench minus inertial bias at the root reference point.
            momentum: Momentum columns passed to parent blocks.
            effort: Wrench projected onto each local motion column.
            passive_force: Material compensation in strain column order.
            inertia_triangle: Packed lower triangle of the local inertia contribution.
            elimination_offsets: Packed start per block when device scratch is needed.
            elimination_scratch: Per-world triangles exceeding shared memory capacity.
        """

        ranges: wp.array[wp.vec4i]
        active_columns: wp.array[wp.vec2i]
        scratch_offsets: wp.array[wp.vec3i]
        stress: wp.array2d[Vec6d]
        weights: wp.array2d[wp.float64]
        inertia: wp.array2d[matrix]
        wrench: wp.array2d[vector]
        momentum: wp.array2d[vector]
        effort: wp.array2d[wp.float64]
        passive_force: wp.array2d[wp.float64]
        inertia_triangle: wp.array2d[wp.float64]
        elimination_offsets: wp.array[int]
        elimination_scratch: wp.array2d[wp.float64]

    @wp.struct
    class RecursiveFactors:
        """Device schedule and storage for recursive elimination.

        Attributes:
            column_prefixes: Node pairs and coordinate ranges for motion accumulation.
            elimination_blocks: Local coordinate ranges, parent indices and source ranges.
            block_sources: Mass sites and child blocks in reduction order.
            articulated_inertia: Spatial inertia passed from each block to its parent.
            boundary_vectors: Wrenches in the inward pass and accelerations in the outward pass.
            inertia_coupling_columns: Momentum columns linking nonroot blocks to parent motion. Root slots are unused.
            local_ldl_factors: Lower triangular factors and diagonal pivots per block.
        """

        column_prefixes: wp.array2d[int]
        elimination_blocks: wp.array2d[int]
        block_sources: wp.array2d[int]
        articulated_inertia: wp.array2d[matrix]
        boundary_vectors: wp.array2d[vector]
        inertia_coupling_columns: wp.array2d[vector]
        local_ldl_factors: wp.array3d[wp.float64]

    return BlockSiteContributions, RecursiveFactors


SpatialBlockSiteContributions, SpatialRecursiveFactors = _boundary_types(Vec6d, Mat6)
PlanarBlockSiteContributions, PlanarRecursiveFactors = _boundary_types(
    wp.vec3d, wp.mat33d
)


def allocate_recursive_factors(
    block_schedule: BlockSchedule,
    num_worlds: int,
    num_dofs: int,
    device: Any,
    *,
    use_planar_storage: bool = False,
) -> Any:
    """Allocate local elimination storage once for a model group.

    Args:
        block_schedule: Shared coordinate partition and source indices.
        num_worlds: Number of local worlds.
        num_dofs: Velocity width per world.
        device: Selected Warp device.
        use_planar_storage: Use three incoming directions in the world xy plane.

    Returns:
        Per-world buffers and immutable traversal tables.
    """
    result = (
        PlanarRecursiveFactors() if use_planar_storage else SpatialRecursiveFactors()
    )
    vector = wp.vec3d if use_planar_storage else Vec6d
    result.column_prefixes = wp.array(block_schedule.prefixes, dtype=int, device=device)
    result.elimination_blocks = wp.array(
        block_schedule.blocks, dtype=int, device=device
    )
    result.block_sources = wp.array(block_schedule.sources, dtype=int, device=device)
    shape = (num_worlds, len(block_schedule.blocks))
    result.articulated_inertia = wp.empty(
        shape, dtype=wp.mat33d if use_planar_storage else Mat6, device=device
    )
    result.boundary_vectors = wp.empty(shape, dtype=vector, device=device)
    result.inertia_coupling_columns = wp.empty(
        (num_worlds, num_dofs), dtype=vector, device=device
    )
    # Consecutive CUDA lanes factor the same entry in successive worlds.
    # Keep CPU world slices contiguous and expose the same logical indices.
    if device.is_cuda and block_schedule.independent_blocks.all():
        # Panel workers read adjacent columns of the reversed triangle.
        result.local_ldl_factors = wp.empty(
            (num_worlds, block_schedule.width, num_dofs),
            dtype=wp.float64,
            device=device,
        ).transpose((0, 2, 1))
    elif device.is_cuda:
        result.local_ldl_factors = wp.empty(
            (num_dofs, block_schedule.width, num_worlds),
            dtype=wp.float64,
            device=device,
        ).transpose((2, 0, 1))
    else:
        result.local_ldl_factors = wp.empty(
            (num_worlds, num_dofs, block_schedule.width),
            dtype=wp.float64,
            device=device,
        )
    return result


@wp.func
def spatial_inertia(position: wp.vec3d, tensor: wp.mat33d, mass: wp.float64) -> Mat6:
    """Shift central inertia to the root reference point.

    Args:
        position: Center position in world axes.
        tensor: Central rotational inertia in world axes.
        mass: Site mass.

    Returns:
        Spatial inertia in angular, linear order.
    """
    c = wp.skew(position)
    h = c * mass
    a = tensor + wp.transpose(c) * h
    z = wp.float64(0.0)
    return Mat6(
        a[0, 0],
        a[0, 1],
        a[0, 2],
        h[0, 0],
        h[0, 1],
        h[0, 2],
        a[1, 0],
        a[1, 1],
        a[1, 2],
        h[1, 0],
        h[1, 1],
        h[1, 2],
        a[2, 0],
        a[2, 1],
        a[2, 2],
        h[2, 0],
        h[2, 1],
        h[2, 2],
        h[0, 0],
        h[1, 0],
        h[2, 0],
        mass,
        z,
        z,
        h[0, 1],
        h[1, 1],
        h[2, 1],
        z,
        mass,
        z,
        h[0, 2],
        h[1, 2],
        h[2, 2],
        z,
        z,
        mass,
    )


@wp.func
def _zero_boundary_vector(vectors: wp.array2d[Any]) -> Any:
    """Construct a zero boundary vector.

    Args:
        vectors: Storage defining the vector type.

    Returns:
        A zero velocity or wrench with the selected dimension.
    """
    if wp.static(len(vectors.dtype) == 3):
        return wp.vec3d()
    else:
        return Vec6d()


@wp.func
def _zero_boundary_inertia(vectors: wp.array2d[Any]) -> Any:
    """Construct the zero inertia for a block.

    Args:
        vectors: Boundary storage selecting the active axes.

    Returns:
        Zero planar or spatial inertia.
    """
    if wp.static(len(vectors.dtype) == 3):
        return wp.mat33d()
    else:
        return Mat6()


@wp.func
def recover_boundary_acceleration(
    factors: Any,
    motion_columns: wp.array3d[Any],
    world: int,
    block: int,
    boundary_vectors: wp.array2d[Any],
    result: wp.array2d[wp.float64],
) -> None:
    """Transport the solved parent acceleration to a block entrance.

    Args:
        factors: Retained tree factors.
        motion_columns: Local motion columns.
        world: Group row.
        block: Block index.
        boundary_vectors: Boundary accelerations for this load.
        result: Recovered parent accelerations.

    Returns:
        None. Store the acceleration used by all rows of the child.
    """
    parent = factors.elimination_blocks[block, 2]
    boundary_acceleration = _zero_boundary_vector(boundary_vectors)
    if parent >= 0:
        attach = factors.elimination_blocks[block, 3]
        boundary_acceleration = boundary_vectors[world, parent]
        start = factors.elimination_blocks[parent, 0]
        for k in range(factors.elimination_blocks[parent, 1] - start):
            boundary_acceleration += (
                motion_columns[world, attach, k] * result[world, start + k]
            )
    boundary_vectors[world, block] = boundary_acceleration


@wp.func
def recover_block(
    factors: Any,
    motion_columns: wp.array3d[Any],
    world: int,
    block: int,
    boundary_vectors: wp.array2d[Any],
    result: wp.array2d[wp.float64],
) -> int:
    """Substitute the parent acceleration at the current attachment.

    Args:
        factors: Retained tree factors.
        motion_columns: Local motion columns.
        world: Group row.
        block: Block index.
        boundary_vectors: Wrenches and accelerations private to this load.
        result: Solved loads overwritten with accelerations.

    Returns:
        Numerical status of the local substitution.
    """
    code = int(0)
    recover_boundary_acceleration(
        factors, motion_columns, world, block, boundary_vectors, result
    )
    parent = factors.elimination_blocks[block, 2]
    boundary_acceleration = boundary_vectors[world, block]
    first = factors.elimination_blocks[block, 0]
    for j in range(first, factors.elimination_blocks[block, 1]):
        rhs = result[world, j]
        if parent >= 0:
            rhs -= wp.dot(
                boundary_acceleration, factors.inertia_coupling_columns[world, j]
            )
        for k in range(j - first):
            rhs -= factors.local_ldl_factors[world, j, k] * result[world, first + k]
        result[world, j] = rhs / factors.local_ldl_factors[world, j, j - first]
        if not wp.isfinite(result[world, j]):
            code = _INVALID
    return code


@wp.func
def _recover_accelerations(
    factors: Any,
    motion_columns: wp.array3d[Any],
    world: int,
    boundary_vectors: wp.array2d[Any],
    result: wp.array2d[wp.float64],
) -> int:
    """Recover local accelerations from the solved parent boundary motion.

    Args:
        factors: Factored local equations.
        motion_columns: Motion columns relative to each block entrance.
        world: Local world.
        boundary_vectors: Wrenches and accelerations private to this load.
        result: Reduced efforts overwritten with accelerations.

    Returns:
        Numerical status for this row.
    """
    code = int(0)
    count = factors.elimination_blocks.shape[0]
    for b in range(count):
        if code != 0:
            break
        code = recover_block(
            factors, motion_columns, world, b, boundary_vectors, result
        )
    return code


@wp.func
def solve_recursive_load(
    factors: Any,
    motion_columns: wp.array3d[Any],
    world: int,
    boundary_vectors: wp.array2d[Any],
    result: wp.array2d[wp.float64],
) -> int:
    """Apply a retained tree factorization in place.

    Args:
        factors: Retained tree factors.
        motion_columns: Local motion columns.
        world: Group row.
        boundary_vectors: Wrenches and accelerations private to this load.
        result: Generalized force overwritten by the solution.

    Returns:
        Numerical status for this solve.
    """
    count = factors.elimination_blocks.shape[0]
    for rev in range(count):
        b = count - 1 - rev
        first = factors.elimination_blocks[b, 0]
        width = factors.elimination_blocks[b, 1] - first
        parent = factors.elimination_blocks[b, 2]
        boundary_wrench = _zero_boundary_vector(boundary_vectors)
        for item in range(
            factors.elimination_blocks[b, 4], factors.elimination_blocks[b, 5]
        ):
            child = factors.block_sources[item, 2]
            if child >= 0:
                node = factors.block_sources[item, 0]
                force = boundary_vectors[world, child]
                if parent >= 0:
                    boundary_wrench += force
                for a in range(width):
                    result[world, first + a] += wp.dot(
                        force,
                        motion_columns[world, node, a],
                    )
        for step in range(width):
            a = width - 1 - step
            j = first + a
            scaled = result[world, j] / factors.local_ldl_factors[world, j, a]
            if parent >= 0:
                boundary_wrench -= factors.inertia_coupling_columns[world, j] * scaled
            for k in range(a):
                result[world, first + k] -= (
                    factors.local_ldl_factors[world, j, k] * scaled
                )
        if parent >= 0:
            boundary_vectors[world, b] = boundary_wrench
    return _recover_accelerations(
        factors, motion_columns, world, boundary_vectors, result
    )


@wp.kernel(enable_backward=False, module="unique")
def solve_recursive_load_kernel(
    factors: Any,
    motion_columns: wp.array3d[Any],
    generalized_load: wp.array2d[Any],
    result: wp.array2d[wp.float64],
) -> None:
    """Apply the saved symmetric factorization to a force or adjoint.

    Args:
        factors: Private factors and scratch for a linearization.
        motion_columns: Motion columns saved at the linearization point.
        generalized_load: One shared row or a row per world.
        result: Product in generalized velocity order.

    Returns:
        None. Write one world per thread.
    """
    world = wp.tid()
    for j in range(result.shape[1]):
        result[world, j] = wp.float64(
            generalized_load[world % generalized_load.shape[0], j]
        )
    solve_recursive_load(
        factors, motion_columns, world, factors.boundary_vectors, result
    )


@wp.func
def accumulate_columns(
    motion_workspace: MotionWorkspace,
    factors: Any,
    world: int,
    prefix_index: int,
) -> None:
    """Combine local columns with the preceding interval of the same block.

    Args:
        motion_workspace: Transported motion columns.
        factors: Block prefix records.
        world: Group row.
        prefix_index: Prefix record index.

    Returns:
        None. Update the columns of the destination node in place.
    """
    columns = block_columns(motion_workspace, factors.boundary_vectors)
    node = factors.column_prefixes[prefix_index, 0]
    prev = factors.column_prefixes[prefix_index, 1]
    shift = factors.column_prefixes[prefix_index, 2]
    local_width = factors.column_prefixes[prefix_index, 3]
    # A clipped path may group several adjacent cells. Move the new
    # columns backwards in storage order to preserve overlapping inputs.
    for step in range(local_width):
        a = local_width - 1 - step
        col = columns[world, node, a]
        if shift == 0 or int(motion_workspace.steps[prev, traversal.START]) == int(
            motion_workspace.steps[node, traversal.START]
        ):
            col += columns[world, prev, shift + a]
        columns[world, node, shift + a] = col
    for k in range(shift):
        columns[world, node, k] = columns[world, prev, k]


@wp.func
def eval_site_inertia_and_wrench(
    dynamics_workspace: DynamicsWorkspace,
    motion_workspace: MotionWorkspace,
    world: int,
    site: int,
    gravity: wp.vec3d,
    vectors: wp.array2d[Any],
) -> tuple[Any, Any]:
    """Shift a mass site's inertia and net wrench to the root reference point.

    Args:
        dynamics_workspace: Evaluated mass properties.
        motion_workspace: Site poses and velocity dependent acceleration.
        world: Local world index.
        site: Mass site index.
        gravity: Gravitational acceleration in world axes.
        vectors: Boundary storage determining the projected axes.

    Returns:
        Spatial inertia and gravity wrench minus the bias wrench.
    """
    mass = dynamics_workspace.masses[world, site]
    if wp.static(len(vectors.dtype) == 3):
        position, bias = planar_point_dynamics(
            motion_workspace,
            world,
            motion_workspace.targets[site],
            mass,
            not dynamics_workspace.inertia_only,
        )
        force = wp.vec2d()
        if not dynamics_workspace.inertia_only:
            force = wp.vec2d(
                mass.mass * gravity[0] - bias[1], mass.mass * gravity[1] - bias[2]
            )
        torque = bias[0]
        x = position[0]
        y = position[1]
        m = mass.mass
        zero = wp.float64(0.0)
        inertia = wp.mat33d(
            mass.inertia_com[2, 2] + m * (x * x + y * y),
            -m * y,
            m * x,
            -m * y,
            m,
            zero,
            m * x,
            zero,
            m,
        )
        return inertia, wp.vec3d(
            x * force[1] - y * force[0] - torque, force[0], force[1]
        )
    else:
        position, tensor, acc, moment = point_dynamics(
            dynamics_workspace,
            motion_workspace,
            world,
            motion_workspace.targets[site],
            mass,
            not dynamics_workspace.inertia_only,
        )
        force = wp.vec3d()
        if not dynamics_workspace.inertia_only:
            force = mass.mass * (gravity - acc)
        return spatial_inertia(position, tensor, mass.mass), spatial_vector(
            wp.cross(position, force) - moment, force
        )


@wp.func
def _add_spatial_inertia(inertia: Any, source: Any) -> Any:
    """Accumulate one symmetric contribution in the lower triangle.

    Args:
        inertia: Partial spatial inertia in world axes.
        source: Child or site inertia at the same origin.

    Returns:
        Updated lower triangle. The upper triangle is unused until export.
    """
    for i in range(wp.static(len(inertia))):
        for k in range(wp.static(len(inertia))):
            if wp.static(i >= k):
                inertia[i, k] += source[i, k]
    return inertia


@wp.func
def _reduce_spatial_inertia(
    inertia: Any, momentum: Any, inverse_pivot: wp.float64
) -> Any:
    """Apply one symmetric pivot update to the parent inertia.

    Args:
        inertia: Accumulated lower triangle in world axes.
        momentum: Coupling column for the eliminated coordinate.
        inverse_pivot: Reciprocal diagonal of the current pivot.

    Returns:
        Lower triangle after the rank one update.
    """
    scaled = momentum * inverse_pivot
    for i in range(wp.static(len(inertia))):
        for k in range(wp.static(len(inertia))):
            if wp.static(i >= k):
                inertia[i, k] -= momentum[i] * scaled[k]
    return inertia


@wp.func
def eliminate_block(
    packed_params: wp.array2d[wp.float64],
    configuration_offset: int,
    num_dofs: int,
    motion_workspace: MotionWorkspace,
    dynamics_workspace: DynamicsWorkspace,
    factors: Any,
    world: int,
    block: int,
    gravity: wp.vec3d,
    result: wp.array2d[wp.float64],
) -> int:
    """Gather sources in order, factor one block and store its boundary load.

    Args:
        packed_params: Packed fields and state.
        configuration_offset: Velocity-aligned configuration start.
        num_dofs: Velocity width.
        motion_workspace: World motion and local columns.
        dynamics_workspace: Mass properties, passive effort and armature.
        factors: Block schedule and factor storage.
        world: Group row.
        block: Block index.
        gravity: World gravity.
        result: Reduced efforts in velocity order.

    Returns:
        Singular status for a failed pivot, otherwise zero.
    """
    code = int(0)
    zero = wp.float64(0.0)
    first = factors.elimination_blocks[block, 0]
    width = factors.elimination_blocks[block, 1] - first
    parent = factors.elimination_blocks[block, 2]
    inertia = _zero_boundary_inertia(factors.boundary_vectors)
    boundary_wrench = _zero_boundary_vector(factors.boundary_vectors)
    for a in range(width):
        j = first + a
        if parent >= 0:
            factors.inertia_coupling_columns[world, j] = _zero_boundary_vector(
                factors.boundary_vectors
            )
        if not dynamics_workspace.inertia_only:
            result[world, j] = (
                packed_params[world, configuration_offset + 2 * num_dofs + j]
                - dynamics_workspace.terms[world, j]
            )
        for k in range(a):
            factors.local_ldl_factors[world, j, k] = zero
        factors.local_ldl_factors[world, j, a] = dynamics_workspace.terms[
            world, num_dofs + j
        ]
        if dynamics_workspace.dt > zero:
            slot = 2 * num_dofs + j * dynamics_workspace.max_block_dofs
            for k in range(a + 1):
                factors.local_ldl_factors[world, j, k] += dynamics_workspace.terms[
                    world, slot + a - k
                ]
    for item in range(
        factors.elimination_blocks[block, 4], factors.elimination_blocks[block, 5]
    ):
        node = factors.block_sources[item, 0]
        site = factors.block_sources[item, 1]
        site_inertia = inertia
        force = _zero_boundary_vector(factors.boundary_vectors)
        if site < 0:
            child = factors.block_sources[item, 2]
            site_inertia = factors.articulated_inertia[world, child]
            if not dynamics_workspace.inertia_only:
                force = factors.boundary_vectors[world, child]
        else:
            if dynamics_workspace.rigid_group_sizes[site] < 0:
                continue
            site_inertia, force = eval_site_inertia_and_wrench(
                dynamics_workspace,
                motion_workspace,
                world,
                site,
                gravity,
                factors.boundary_vectors,
            )
        if parent >= 0:
            inertia = _add_spatial_inertia(inertia, site_inertia)
            boundary_wrench += force
        for a in range(width):
            j = first + a
            screw = block_columns(motion_workspace, factors.boundary_vectors)[
                world, node, a
            ]
            momentum = site_inertia * screw
            if parent >= 0:
                factors.inertia_coupling_columns[world, j] += momentum
            if not dynamics_workspace.inertia_only:
                result[world, j] += wp.dot(force, screw)
            for k in range(a + 1):
                factors.local_ldl_factors[world, j, k] += wp.dot(
                    momentum,
                    block_columns(motion_workspace, factors.boundary_vectors)[
                        world, node, k
                    ],
                )
    # Reverse scalar LDL^T within the block. Preserve factors for recovery.
    for step in range(width):
        a = width - 1 - step
        j = first + a
        pivot = factors.local_ldl_factors[world, j, a]
        if not wp.isfinite(pivot) or pivot <= zero:
            code = _SINGULAR
            break
        inv = wp.float64(1.0) / pivot
        inertia_coupling_column = _zero_boundary_vector(factors.boundary_vectors)
        rhs = zero
        if not dynamics_workspace.inertia_only:
            rhs = result[world, j]
        if parent >= 0:
            inertia_coupling_column = factors.inertia_coupling_columns[world, j]
            inertia = _reduce_spatial_inertia(inertia, inertia_coupling_column, inv)
            boundary_wrench -= inertia_coupling_column * (rhs * inv)
        for k in range(a):
            scale = factors.local_ldl_factors[world, j, k] * inv
            if not dynamics_workspace.inertia_only:
                result[world, first + k] -= scale * rhs
            if parent >= 0:
                factors.inertia_coupling_columns[world, first + k] -= (
                    inertia_coupling_column * scale
                )
            for column in range(k + 1):
                factors.local_ldl_factors[world, first + k, column] -= (
                    scale * factors.local_ldl_factors[world, j, column]
                )
    if parent >= 0:
        for i in range(wp.static(len(inertia))):
            for k in range(wp.static(len(inertia))):
                if wp.static(i < k):
                    inertia[i, k] = inertia[k, i]
        factors.articulated_inertia[world, block] = inertia
        factors.boundary_vectors[world, block] = boundary_wrench
    return code


@wp.func
def _clear_column_padding(motion_workspace: MotionWorkspace, world: int) -> None:
    """Clear unused slots before combining compact motion columns.

    Args:
        motion_workspace: Traversal with block-local column storage.
        world: Local world index.

    Returns:
        None. Preserve the active prefix of each increment.
    """
    for node in range(1, motion_workspace.steps.shape[0]):
        start, stop = active_columns(motion_workspace, node)
        for col_index in range(stop - start, column_count(motion_workspace)):
            store_column(motion_workspace, world, node, col_index, Vec6d())


@wp.func
def solve_recursive_dynamics(
    world: int,
    packed_params: wp.array2d[wp.float64],
    configuration_offset: int,
    num_dofs: int,
    motion_workspace: MotionWorkspace,
    dynamics_workspace: DynamicsWorkspace,
    factors: Any,
    result: wp.array2d[wp.float64],
    status_codes: wp.array[int],
) -> None:
    """Eliminate one joint or GVS cell at a time, then recover accelerations.

    Args:
        world: Packed row to solve.
        packed_params: Packed fields, configuration, velocity and total effort.
        configuration_offset: Start of the velocity aligned configuration slice.
        num_dofs: Generalized velocity width.
        motion_workspace: Local motion increments and world poses.
        dynamics_workspace: Mass descriptors, passive effort and armature.
        factors: Elimination order and reusable factors.
        result: Acceleration buffer.
        status_codes: Per-world status.

    Returns:
        None. Factor each local inertia with reverse LDL elimination. A
        nonpositive pivot fails even when the applied load vanishes.
    """
    reuse = match_projection(
        dynamics_workspace, packed_params, world, configuration_offset, num_dofs
    )
    if not reuse and dynamics_workspace.projection_motion_codes.shape[0] == 0:
        _clear_column_padding(motion_workspace, world)
    code = _prepare_recursive_dynamics(
        packed_params,
        configuration_offset,
        num_dofs,
        motion_workspace,
        dynamics_workspace,
        world,
        not dynamics_workspace.inertia_only,
        reuse,
    )
    gravity = wp.vec3d(
        packed_params[world, 0], packed_params[world, 1], packed_params[world, 2]
    )
    # Motion due to this cell only, accumulated to each sample.
    if not reuse and dynamics_workspace.projection_motion_codes.shape[0] == 0:
        for j in range(factors.column_prefixes.shape[0]):
            accumulate_columns(motion_workspace, factors, world, j)
    count = factors.elimination_blocks.shape[0]
    for rev in range(count):
        if code != 0:
            break
        b = count - 1 - rev
        code = eliminate_block(
            packed_params,
            configuration_offset,
            num_dofs,
            motion_workspace,
            dynamics_workspace,
            factors,
            world,
            b,
            gravity,
            result,
        )
    if code == 0 and not dynamics_workspace.inertia_only:
        code = _recover_accelerations(
            factors,
            block_columns(motion_workspace, factors.boundary_vectors),
            world,
            factors.boundary_vectors,
            result,
        )
    status_codes[world] = code
    if code != 0:
        for j in range(num_dofs):
            result[world, j] = wp.float64(wp.nan)


@wp.kernel(enable_backward=False, module="unique")
def forward_dynamics_kernel(
    first_world: int,
    packed_params: wp.array2d[wp.float64],
    configuration_offset: int,
    num_dofs: int,
    motion_workspace: MotionWorkspace,
    dynamics_workspace: DynamicsWorkspace,
    factors: Any,
    result: wp.array2d[wp.float64],
    status_codes: wp.array[int],
) -> None:
    """Solve each world in one fused traversal on CPU or CUDA.

    Args:
        first_world: First packed row assigned to this launch.
        packed_params: Packed fields, configuration, velocity and total effort.
        configuration_offset: Start of the velocity aligned configuration slice.
        num_dofs: Generalized velocity width.
        motion_workspace: Local motion increments and world poses.
        dynamics_workspace: Mass descriptors, passive effort and armature.
        factors: Elimination order and reusable factors.
        result: Acceleration buffer.
        status_codes: Per-world status.

    Returns:
        None. Factor each local inertia with reverse LDL elimination. A
        nonpositive pivot fails even when the applied load vanishes.
    """
    solve_recursive_dynamics(
        first_world + wp.tid(),
        packed_params,
        configuration_offset,
        num_dofs,
        motion_workspace,
        dynamics_workspace,
        factors,
        result,
        status_codes,
    )
