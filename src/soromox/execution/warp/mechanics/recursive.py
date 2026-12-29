# ruff: noqa: UP018
"""Tree inertia products, inverse dynamics and direct block elimination."""

from typing import Any

import warp as wp

from ...mechanics import traversal
from ...mechanics.blocks import BlockSchedule
from ...status import OPERATION_IDS, StatusCode
from ..math.spatial import Mat6, Vec6d, angular_part, linear_part
from .assembly import (
    Dynamics,
    eval_site_mass_properties,
    joint_terms,
    point_dynamics,
    update_cached_params,
)
from .kinematics import (
    Path,
    active_columns,
    eval_frame_motion,
    point_column,
    spatial_vector,
)

wp.set_module_options({"enable_backward": False})
_PRODUCT = wp.constant(OPERATION_IDS["inertia_product"])
_INVALID = wp.constant(int(StatusCode.INVALID_INPUT))
_SINGULAR = wp.constant(int(StatusCode.SINGULAR))


@wp.func
def _project_generalized_effort(
    path: Path,
    data: Dynamics,
    world: int,
    num_dofs: int,
    gravity: wp.vec3d,
    compute_compensation: bool,
) -> None:
    """Propagate accelerations outward and sum world origin wrenches inward.

    Args:
        path: World poses and relative motion columns.
        data: Site inertias and work vectors laid out as passive, armature, direction, product.
        world: Local world row.
        num_dofs: Number of velocity coordinates.
        gravity: Gravitational acceleration.
        compute_compensation: Include velocity, gravity and constitutive compensation.

    Returns:
        None. Write the product into the final work vector.
    """
    data.accelerations[world, 0] = Vec6d()
    data.reactions[world, 0] = Vec6d()
    for j in range(num_dofs):
        value = data.terms[world, num_dofs + j] * data.terms[world, 2 * num_dofs + j]
        if compute_compensation:
            value += data.terms[world, j]
        data.terms[world, 3 * num_dofs + j] = value
    count = path.steps.shape[0]
    for node in range(1, count):
        start, stop = active_columns(path, node)
        parent = int(path.steps[node, traversal.PARENT])
        spatial_acceleration = data.accelerations[world, parent]
        for j in range(start, stop):
            spatial_acceleration += (
                path.columns[world, node, j - start]
                * data.terms[world, 2 * num_dofs + j]
            )
        data.accelerations[world, node] = spatial_acceleration
        data.reactions[world, node] = Vec6d()
    for i in range(data.sites.shape[0]):
        if data.rigid_group_sizes[i] < 0:
            continue
        node = path.targets[i]
        motion = path.poses[world, node]
        body = data.masses[world, i]
        position = motion.position + motion.rotation * body.com
        tensor = motion.rotation * body.inertia_com * wp.transpose(motion.rotation)
        spatial_acceleration = data.accelerations[world, node]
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
        data.reactions[world, node] += spatial_vector(moment, f)
    for k in range(1, count):
        node = count - k
        start, stop = active_columns(path, node)
        wrench = data.reactions[world, node]
        for j in range(start, stop):
            data.terms[world, 3 * num_dofs + j] += wp.dot(
                path.columns[world, node, j - start], wrench
            )
        parent = int(path.steps[node, traversal.PARENT])
        data.reactions[world, parent] += wrench


@wp.func
def _prepare_recursive_dynamics(
    params: wp.array2d[wp.float64],
    offset: int,
    num_dofs: int,
    path: Path,
    data: Dynamics,
    world: int,
    compute_bias_acceleration: bool,
) -> int:
    """Refresh motion, material properties and loads for one world.

    Args:
        params: Packed fields and operands.
        offset: Configuration offset.
        num_dofs: Velocity width.
        path: Relative columns and motion buffers.
        data: Joint and mass site buffers.
        world: Group row.
        compute_bias_acceleration: Include convective acceleration.

    Returns:
        Input validity code before projection.
    """
    code = int(0)
    zero = wp.float64(0.0)
    valid = eval_frame_motion(
        path, params, world, offset, num_dofs, True, compute_bias_acceleration
    )
    if not joint_terms(data, params, world, offset, num_dofs) or not valid:
        code = _INVALID
    for i in range(params.shape[1]):
        if not wp.isfinite(params[world, i]):
            code = _INVALID
    compute_rigid_inertia = update_cached_params(data, params, world)
    for i in range(data.sites.shape[0]):
        if data.rigid_group_sizes[i] < 0:
            continue
        body = eval_site_mass_properties(
            data, path, params, world, offset, num_dofs, i, compute_rigid_inertia
        )
        if body.mass < zero:
            code = _INVALID
        data.masses[world, i] = body
    return code


@wp.kernel
def generalized_effort_kernel(
    first_world: int,
    params: wp.array2d[wp.float64],
    offset: int,
    num_dofs: int,
    path: Path,
    data: Dynamics,
    operation_id: int,
    result: wp.array2d[wp.float64],
    status_codes: wp.array[int],
) -> None:
    """Apply the inertia operator or compute inverse dynamics.

    Launch one thread per world. Each thread owns the motion, reaction and
    solver scratch for its row until the result and status have been written.

    Args:
        first_world: First packed row assigned to this launch.
        params: Packed physical fields, state and forcing.
        offset: Start of the velocity aligned configuration slice.
        num_dofs: Velocity width.
        path: Kinematic traversal and relative column storage.
        data: Mass descriptors and reusable scratch.
        operation_id: Requested inertia product or inverse dynamics.
        result: Output rows.
        status_codes: Per world failure codes.

    Returns:
        None. Record the generalized effort and validity.
    """
    world = first_world + wp.tid()
    code = _prepare_recursive_dynamics(
        params, offset, num_dofs, path, data, world, operation_id != _PRODUCT
    )
    gravity = wp.vec3d(params[world, 0], params[world, 1], params[world, 2])
    for j in range(num_dofs):
        data.terms[world, 2 * num_dofs + j] = params[world, offset + 2 * num_dofs + j]
    _project_generalized_effort(
        path, data, world, num_dofs, gravity, operation_id != _PRODUCT
    )
    for j in range(num_dofs):
        result[world, j] = data.terms[world, 3 * num_dofs + j]
    for j in range(num_dofs):
        if code == 0 and not wp.isfinite(result[world, j]):
            code = _INVALID
    status_codes[world] = code
    if code != 0:
        for j in range(num_dofs):
            result[world, j] = wp.float64(wp.nan)


@wp.struct
class RecursiveFactors:
    """Device schedule, articulated inertia, reduced loads and local LDL factors."""

    prefix: wp.array2d[int]
    blocks: wp.array2d[int]
    sources: wp.array2d[int]
    inertia: wp.array2d[Mat6]
    load: wp.array2d[Vec6d]
    coupling: wp.array2d[Vec6d]
    diagonal: wp.array3d[wp.float64]


def allocate_recursive_factors(
    schedule: BlockSchedule, num_worlds: int, num_dofs: int, device: Any
) -> RecursiveFactors:
    """Allocate local elimination storage once for a model group.

    Args:
        schedule: Shared coordinate partition and source indices.
        num_worlds: Number of local worlds.
        num_dofs: Velocity width per world.
        device: Selected Warp device.

    Returns:
        Per-world buffers and immutable traversal tables.
    """
    result = RecursiveFactors()
    result.prefix = wp.array(schedule.prefixes, dtype=int, device=device)
    result.blocks = wp.array(schedule.blocks, dtype=int, device=device)
    result.sources = wp.array(schedule.sources, dtype=int, device=device)
    shape = (num_worlds, len(schedule.blocks))
    result.inertia = wp.empty(shape, dtype=Mat6, device=device)
    result.load = wp.empty(shape, dtype=Vec6d, device=device)
    result.coupling = wp.empty((num_worlds, num_dofs), dtype=Vec6d, device=device)
    result.diagonal = wp.empty(
        (num_worlds, num_dofs, schedule.width), dtype=wp.float64, device=device
    )
    return result


@wp.func
def spatial_inertia(position: wp.vec3d, tensor: wp.mat33d, mass: wp.float64) -> Mat6:
    """Shift central inertia to the world origin.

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
def recover_block(
    factors: RecursiveFactors,
    columns: wp.array3d[Vec6d],
    world: int,
    result: wp.array2d[wp.float64],
    block: int,
) -> int:
    """Substitute the parent acceleration at the current attachment.

    Args:
        factors: Factors and boundary accelerations.
        columns: Local motion columns.
        world: Group row.
        result: Solved loads overwritten with accelerations.
        block: Block index.

    Returns:
        Numerical status of the local substitution.
    """
    code = int(0)
    parent = factors.blocks[block, 2]
    base = Vec6d()
    if parent >= 0:
        attach = factors.blocks[block, 3]
        base = factors.load[world, parent]
        start = factors.blocks[parent, 0]
        for k in range(factors.blocks[parent, 1] - start):
            base += columns[world, attach, k] * result[world, start + k]
    factors.load[world, block] = base
    first = factors.blocks[block, 0]
    for j in range(first, factors.blocks[block, 1]):
        rhs = result[world, j] - wp.dot(base, factors.coupling[world, j])
        for k in range(j - first):
            rhs -= factors.diagonal[world, j, k] * result[world, first + k]
        result[world, j] = rhs / factors.diagonal[world, j, j - first]
        if not wp.isfinite(result[world, j]):
            code = _INVALID
    return code


@wp.func
def _recover_accelerations(
    factors: RecursiveFactors,
    columns: wp.array3d[Vec6d],
    world: int,
    result: wp.array2d[wp.float64],
) -> int:
    """Recover local accelerations from the solved parent boundary motion.

    Args:
        factors: Factored local equations with reusable spatial load scratch.
        columns: Motion columns relative to each block entrance.
        world: Local world.
        result: Reduced efforts overwritten with accelerations.

    Returns:
        Numerical status for this row.
    """
    code = int(0)
    count = factors.blocks.shape[0]
    for b in range(count):
        if code != 0:
            break
        code = recover_block(factors, columns, world, result, b)
    return code


@wp.func
def solve_recursive_load(
    factors: RecursiveFactors,
    columns: wp.array3d[Vec6d],
    world: int,
    result: wp.array2d[wp.float64],
) -> int:
    """Apply a retained tree factorization in place.

    Args:
        factors: Tree factors and reusable load storage.
        columns: Local motion columns.
        world: Group row.
        result: Generalized force overwritten by the solution.

    Returns:
        Numerical status for this solve.
    """
    count = factors.blocks.shape[0]
    for rev in range(count):
        b = count - 1 - rev
        first = factors.blocks[b, 0]
        width = factors.blocks[b, 1] - first
        load = Vec6d()
        for item in range(factors.blocks[b, 4], factors.blocks[b, 5]):
            child = factors.sources[item, 2]
            if child >= 0:
                node = factors.sources[item, 0]
                force = factors.load[world, child]
                load += force
                for a in range(width):
                    result[world, first + a] += wp.dot(force, columns[world, node, a])
        for step in range(width):
            a = width - 1 - step
            j = first + a
            scaled = result[world, j] / factors.diagonal[world, j, a]
            load -= factors.coupling[world, j] * scaled
            for k in range(a):
                result[world, first + k] -= factors.diagonal[world, j, k] * scaled
        factors.load[world, b] = load
    return _recover_accelerations(factors, columns, world, result)


@wp.kernel
def solve_recursive_inertia_kernel(
    factors: RecursiveFactors,
    columns: wp.array3d[Vec6d],
    seed: wp.array2d[Any],
    result: wp.array2d[wp.float64],
) -> None:
    """Apply the saved symmetric factorization to a force or adjoint seed.

    Args:
        factors: Private factors and scratch for a linearization.
        columns: Motion columns saved at the linearization point.
        seed: One shared row or a row per world.
        result: Product in generalized velocity order.

    Returns:
        None. Write one world per thread.
    """
    world = wp.tid()
    for j in range(result.shape[1]):
        result[world, j] = wp.float64(seed[world % seed.shape[0], j])
    solve_recursive_load(factors, columns, world, result)


@wp.func
def accumulate_columns(
    path: Path, factors: RecursiveFactors, world: int, prefix_index: int
) -> None:
    """Combine local columns with the preceding interval of the same block.

    Args:
        path: Transported motion columns.
        factors: Block prefix records.
        world: Group row.
        prefix_index: Prefix record index.

    Returns:
        None. Update the columns of the destination node in place.
    """
    node = factors.prefix[prefix_index, 0]
    prev = factors.prefix[prefix_index, 1]
    shift = factors.prefix[prefix_index, 2]
    local_width = factors.prefix[prefix_index, 3]
    # A clipped path may group several adjacent cells. Move the new
    # columns backwards in storage order to preserve overlapping inputs.
    for step in range(local_width):
        a = local_width - 1 - step
        col = path.columns[world, node, a]
        if shift == 0 or int(path.steps[prev, traversal.START]) == int(
            path.steps[node, traversal.START]
        ):
            col += path.columns[world, prev, shift + a]
        path.columns[world, node, shift + a] = col
    for k in range(shift):
        path.columns[world, node, k] = path.columns[world, prev, k]


@wp.func
def eliminate_block(
    params: wp.array2d[wp.float64],
    offset: int,
    num_dofs: int,
    path: Path,
    data: Dynamics,
    factors: RecursiveFactors,
    world: int,
    block: int,
    gravity: wp.vec3d,
    result: wp.array2d[wp.float64],
) -> int:
    """Gather sources in order, factor one block and store its boundary load.

    Args:
        params: Packed fields and state.
        offset: Velocity-aligned configuration start.
        num_dofs: Velocity width.
        path: World motion and local columns.
        data: Mass properties, passive effort and armature.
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
    first = factors.blocks[block, 0]
    width = factors.blocks[block, 1] - first
    parent = factors.blocks[block, 2]
    inertia = Mat6()
    load = Vec6d()
    for a in range(width):
        j = first + a
        factors.coupling[world, j] = Vec6d()
        result[world, j] = (
            params[world, offset + 2 * num_dofs + j] - data.terms[world, j]
        )
        for k in range(a):
            factors.diagonal[world, j, k] = zero
        factors.diagonal[world, j, a] = data.terms[world, num_dofs + j]
        if data.dt > zero:
            slot = 2 * num_dofs + j * data.step_width
            for k in range(a + 1):
                factors.diagonal[world, j, k] += data.terms[world, slot + a - k]
    for item in range(factors.blocks[block, 4], factors.blocks[block, 5]):
        node = factors.sources[item, 0]
        site = factors.sources[item, 1]
        site_inertia = Mat6()
        force = Vec6d()
        if site < 0:
            child = factors.sources[item, 2]
            site_inertia = factors.inertia[world, child]
            force = factors.load[world, child]
        else:
            if data.rigid_group_sizes[site] < 0:
                continue
            mass = data.masses[world, site]
            position, tensor, acc, moment = point_dynamics(
                data, path, world, path.targets[site], mass, True
            )
            site_inertia = spatial_inertia(position, tensor, mass.mass)
            f = mass.mass * (gravity - acc)
            force = spatial_vector(wp.cross(position, f) - moment, f)
        if parent >= 0:
            inertia += site_inertia
            load += force
        for a in range(width):
            j = first + a
            screw = path.columns[world, node, a]
            momentum = site_inertia * screw
            if parent >= 0:
                factors.coupling[world, j] += momentum
            result[world, j] += wp.dot(force, screw)
            for k in range(a + 1):
                factors.diagonal[world, j, k] += wp.dot(
                    momentum, path.columns[world, node, k]
                )
    # Reverse scalar LDL^T within the block. Preserve factors for recovery.
    for step in range(width):
        a = width - 1 - step
        j = first + a
        pivot = factors.diagonal[world, j, a]
        if not wp.isfinite(pivot) or pivot <= zero:
            code = _SINGULAR
            break
        inv = wp.float64(1.0) / pivot
        coupling = factors.coupling[world, j]
        rhs = result[world, j]
        if parent >= 0:
            inertia -= wp.outer(coupling, coupling * inv)
            load -= coupling * (rhs * inv)
        for k in range(a):
            scale = factors.diagonal[world, j, k] * inv
            result[world, first + k] -= scale * rhs
            factors.coupling[world, first + k] -= coupling * scale
            for column in range(k + 1):
                factors.diagonal[world, first + k, column] -= (
                    scale * factors.diagonal[world, j, column]
                )
    factors.inertia[world, block] = inertia
    factors.load[world, block] = load
    return code


@wp.kernel
def forward_dynamics_kernel(
    first_world: int,
    params: wp.array2d[wp.float64],
    offset: int,
    num_dofs: int,
    path: Path,
    data: Dynamics,
    factors: RecursiveFactors,
    result: wp.array2d[wp.float64],
    status_codes: wp.array[int],
) -> None:
    """Eliminate one joint or GVS cell at a time, then recover accelerations.

    Args:
        first_world: First packed row assigned to this launch.
        params: Packed fields, configuration, velocity and total effort.
        offset: Start of the velocity aligned configuration slice.
        num_dofs: Generalized velocity width.
        path: Local motion increments and world poses.
        data: Mass descriptors, passive effort and armature.
        factors: Elimination order and reusable factors.
        result: Acceleration buffer.
        status_codes: Per-world status.

    Returns:
        None. Factor each local inertia with reverse LDL elimination. A
        nonpositive pivot fails even when the applied load vanishes.
    """
    world = first_world + wp.tid()
    for node in range(1, path.steps.shape[0]):
        start, stop = active_columns(path, node)
        for col_index in range(stop - start, path.columns.shape[2]):
            path.columns[world, node, col_index] = Vec6d()
    code = _prepare_recursive_dynamics(
        params, offset, num_dofs, path, data, world, True
    )
    gravity = wp.vec3d(params[world, 0], params[world, 1], params[world, 2])
    # Motion due to this cell only, accumulated to each sample.
    for j in range(factors.prefix.shape[0]):
        accumulate_columns(path, factors, world, j)
    count = factors.blocks.shape[0]
    for rev in range(count):
        if code != 0:
            break
        b = count - 1 - rev
        code = eliminate_block(
            params, offset, num_dofs, path, data, factors, world, b, gravity, result
        )
    if code == 0:
        code = _recover_accelerations(factors, path.columns, world, result)
    status_codes[world] = code
    if code != 0:
        for j in range(num_dofs):
            result[world, j] = wp.float64(wp.nan)
