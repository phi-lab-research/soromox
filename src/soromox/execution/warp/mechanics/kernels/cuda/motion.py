# ruff: noqa: UP018
"""Independent local motion followed by ordered spatial composition."""

import warp as wp

from .....mechanics import traversal
from .....status import StatusCode
from ....math.spatial import Vec6d, planar_components
from ... import planar
from ...assembly import (
    DynamicsWorkspace,
    eval_site_mass_properties,
    initialize_armature_and_passive_terms,
    match_projection,
)
from ...kinematics import (
    active_columns,
    eval_increment,
    planar_velocity_column,
    sample_strain_column,
    strain_increment_velocity_column,
)
from ...mechanical_properties import update_cached_params
from ...motion import (
    Motion,
    MotionWorkspace,
    column_count,
    compose_velocity_and_bias_acceleration,
    load_column,
    load_motion,
    store_column,
    store_motion,
    transport,
)

wp.set_module_options({"enable_backward": False})
_INVALID_INPUT = wp.constant(int(StatusCode.INVALID_INPUT))


@wp.func
def evaluate_increment_cuda(
    index: int,
    world: int,
    packed_params: wp.array2d[wp.float64],
    configuration_offset: int,
    num_dofs: int,
    motion_workspace: MotionWorkspace,
    compute_bias: bool,
    valid: wp.array2d[int],
) -> None:
    """Evaluate relative motion concurrently over increments and worlds.

    Launch (increments, worlds) threads. Each writes one relative motion
    and validity flag before composition on the same stream.

    Args:
        index: Relative motion index.
        world: Local world row.
        packed_params: Current physical parameters, state and applied load.
        configuration_offset: Configuration start adjusted for floating coordinates.
        num_dofs: Generalized velocity width.
        motion_workspace: Descriptors and reusable motion buffers.
        compute_bias: Propagate velocity and bias acceleration for the free solve.
        valid: One validity flag per increment and world.

    Returns:
        None. Store local poses, rates, bias accelerations and active columns in the path.
    """

    identity = Motion()
    identity.rotation = wp.diag(wp.vec3d(wp.float64(1.0)))
    ok = eval_increment(
        motion_workspace,
        packed_params,
        world,
        configuration_offset,
        num_dofs,
        index + 1,
        index + 1,
        identity,
        True,
        compute_bias,
        True,
    )
    valid[index, world] = wp.where(ok, 1, 0)


@wp.kernel
def evaluate_increments_cuda_kernel(
    packed_params: wp.array2d[wp.float64],
    configuration_offset: int,
    num_dofs: int,
    motion_workspace: MotionWorkspace,
    compute_bias: bool,
    valid: wp.array2d[int],
) -> None:
    """Evaluate relative motion concurrently over increments and worlds.

    Launch (increments, worlds) threads. Each writes one relative motion
    and validity flag before composition on the same stream.

    Args:
        packed_params: Current physical parameters, state and applied load.
        configuration_offset: Configuration start adjusted for floating coordinates.
        num_dofs: Generalized velocity width.
        motion_workspace: Descriptors and reusable motion buffers.
        compute_bias: Propagate velocity and bias acceleration for the free solve.
        valid: One validity flag per increment and world.

    Returns:
        None. Store local poses, rates, bias accelerations and active columns in the path.
    """
    index, world = wp.tid()
    evaluate_increment_cuda(
        index,
        world,
        packed_params,
        configuration_offset,
        num_dofs,
        motion_workspace,
        compute_bias,
        valid,
    )


@wp.func
def compose_cuda_node_pose(
    motion_workspace: MotionWorkspace,
    world: int,
    node: int,
    base: Motion,
    compute_bias_acceleration: bool,
) -> None:
    """Compose a relative pose and both motion derivatives.

    Args:
        motion_workspace: Relative increments and world motion storage.
        world: Local world.
        node: Current increment.
        base: Motion at its parent.
        compute_bias_acceleration: Propagate velocity and convective acceleration.

    Returns:
        None. Store the world motion at the node.
    """
    if motion_workspace.planar_poses.shape[0] > 0:
        parent = int(motion_workspace.steps[node, traversal.PARENT])
        motion_workspace.planar_poses[world, node] = planar.compose(
            motion_workspace.planar_poses[world, parent],
            motion_workspace.planar_poses[world, node],
            compute_bias_acceleration,
        )
        return
    local = load_motion(motion_workspace, world, node)
    current = Motion()
    current.rotation = base.rotation * local.rotation
    current.position = base.position + base.rotation * local.position
    if compute_bias_acceleration:
        composed_velocity, bias_acceleration = compose_velocity_and_bias_acceleration(
            base, local.velocity, local.bias_acceleration
        )
        current.velocity = composed_velocity
        current.bias_acceleration = bias_acceleration
    store_motion(motion_workspace, world, node, current)


@wp.func
def initialize_motion_root(motion_workspace: MotionWorkspace, world: int) -> None:
    """Set the world pose to identity and clear its velocity columns.

    Args:
        motion_workspace: Reusable motion buffers.
        world: Local world index.

    Returns:
        None. Initialize node zero before composing local increments.
    """
    root = Motion()
    root.rotation = wp.diag(wp.vec3d(wp.float64(1.0)))
    store_motion(motion_workspace, world, 0, root)
    for j in range(column_count(motion_workspace)):
        store_column(motion_workspace, world, 0, j, Vec6d())


@wp.func
def initialize_cuda_motion(
    packed_params: wp.array2d[wp.float64],
    configuration_offset: int,
    num_dofs: int,
    motion_workspace: MotionWorkspace,
    dynamics_workspace: DynamicsWorkspace,
    valid: wp.array2d[int],
    world: int,
) -> bool:
    """Initialize a world before composing its motion increments.

    Args:
        packed_params: Packed inputs.
        configuration_offset: Velocity-aligned configuration start.
        num_dofs: Velocity width.
        motion_workspace: Motion storage.
        dynamics_workspace: Joint and effort buffers.
        valid: Validity of each local increment.
        world: Group row.

    Returns:
        Whether the inputs, joint parameters and increments are valid.
    """
    initialize_motion_root(motion_workspace, world)
    match_projection(
        dynamics_workspace, packed_params, world, configuration_offset, num_dofs
    )
    ok = initialize_armature_and_passive_terms(
        dynamics_workspace, packed_params, world, configuration_offset, num_dofs, True
    )
    for j in range(packed_params.shape[1]):
        if not wp.isfinite(packed_params[world, j]):
            ok = False
    for node in range(1, motion_workspace.steps.shape[0]):
        if valid[node - 1, world] == 0:
            ok = False
    return ok


@wp.func
def compose_motion_cuda(
    world: int,
    packed_params: wp.array2d[wp.float64],
    configuration_offset: int,
    num_dofs: int,
    motion_workspace: MotionWorkspace,
    dynamics_workspace: DynamicsWorkspace,
    valid: wp.array2d[int],
    status_codes: wp.array[int],
) -> None:
    """Compose increments in traversal order and initialize passive loads.

    Launch one thread per world after increment evaluation. Each thread
    replaces local poses in parent order and writes armature, passive terms and status.

    Args:
        world: Local world row.
        packed_params: Packed group inputs.
        configuration_offset: Configuration start adjusted for floating coordinates.
        num_dofs: Generalized velocity width.
        motion_workspace: Local increments in parent order, with the identity at node zero.
        dynamics_workspace: Joint metadata and generalized terms.
        valid: Validity of each local increment.
        status_codes: Diagnostics in group order.

    Returns:
        None. Replace each increment with its spatial motion before visiting children.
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
    for node in range(1, motion_workspace.steps.shape[0]):
        parent = int(motion_workspace.steps[node, traversal.PARENT])
        base = Motion()
        if motion_workspace.planar_poses.shape[0] == 0:
            base = load_motion(motion_workspace, world, parent)
        compose_cuda_node_pose(
            motion_workspace,
            world,
            node,
            base,
            not dynamics_workspace.inertia_only and not dynamics_workspace.gravity_only,
        )
    # Refresh each rigid aggregate once before parallel site projection.
    if update_cached_params(dynamics_workspace, packed_params, world):
        for site in range(dynamics_workspace.rigid_group_sizes.shape[0]):
            if dynamics_workspace.rigid_group_sizes[site] > 0:
                eval_site_mass_properties(
                    dynamics_workspace,
                    motion_workspace,
                    packed_params,
                    world,
                    configuration_offset,
                    num_dofs,
                    site,
                    True,
                )
    status_codes[world] = wp.where(ok, 0, _INVALID_INPUT)


@wp.kernel
def compose_motion_cuda_kernel(
    packed_params: wp.array2d[wp.float64],
    configuration_offset: int,
    num_dofs: int,
    motion_workspace: MotionWorkspace,
    dynamics_workspace: DynamicsWorkspace,
    valid: wp.array2d[int],
    status_codes: wp.array[int],
) -> None:
    """Compose increments in traversal order and initialize passive loads.

    Launch one thread per world after increment evaluation. Each thread
    replaces local poses in parent order and writes armature, passive terms and status.

    Args:
        packed_params: Packed group inputs.
        configuration_offset: Configuration start adjusted for floating coordinates.
        num_dofs: Generalized velocity width.
        motion_workspace: Local increments in parent order, with the identity at node zero.
        dynamics_workspace: Joint metadata and generalized terms.
        valid: Validity of each local increment.
        status_codes: Diagnostics in group order.

    Returns:
        None. Replace each increment with its spatial motion before visiting children.
    """
    world = wp.tid()
    compose_motion_cuda(
        world,
        packed_params,
        configuration_offset,
        num_dofs,
        motion_workspace,
        dynamics_workspace,
        valid,
        status_codes,
    )


@wp.func
def compose_motion_column_cuda(
    world: int, column_index: int, motion_workspace: MotionWorkspace
) -> None:
    """Propagate dense Jacobian columns independently after composing poses.

    Args:
        world: Local world row.
        column_index: Velocity column.
        motion_workspace: World poses and the local columns of each increment.

    Returns:
        None. One thread owns a column throughout the tree in parent order.
    """

    for node in range(1, motion_workspace.steps.shape[0]):
        parent = int(motion_workspace.steps[node, traversal.PARENT])
        start, stop = active_columns(motion_workspace, node)
        if motion_workspace.planar_columns.shape[0] > 0:
            value = motion_workspace.planar_columns[world, parent, column_index]
            if start <= column_index and column_index < stop:
                value += planar.transport(
                    motion_workspace.planar_poses[world, parent],
                    motion_workspace.planar_columns[world, node, column_index],
                )
            motion_workspace.planar_columns[world, node, column_index] = value
            continue
        column = load_column(motion_workspace, world, parent, column_index)
        if start <= column_index and column_index < stop:
            column += transport(
                load_motion(motion_workspace, world, parent),
                load_column(motion_workspace, world, node, column_index),
            )
        store_column(motion_workspace, world, node, column_index, column)


@wp.kernel
def compose_motion_columns_cuda_kernel(motion_workspace: MotionWorkspace) -> None:
    """Propagate dense Jacobian columns independently after composing poses.

    Args:
        motion_workspace: World poses and the local columns of each increment.

    Returns:
        None. One thread owns a column throughout the tree in parent order.
    """
    world, column_index = wp.tid()
    compose_motion_column_cuda(world, column_index, motion_workspace)


@wp.func
def evaluate_strain_column_cuda(
    motion: MotionWorkspace, packed: wp.array2d[wp.float64], task: int, world: int
) -> None:
    """Evaluate a disjoint local velocity column from shared Magnus samples.

    Args:
        motion: Traversal and column storage.
        packed: Physical parameters in local world order.
        task: Index into the variable strain column table.
        world: Local world index.

    Returns:
        None. Store the column before composing parent motion.
    """
    item = motion.strain_columns[task]
    node = item[0]
    j = item[1]
    data = motion.strain_increments[item[2], world]
    left, right = sample_strain_column(
        motion, packed, world, node, j, data.samples, False
    )
    planar = int(motion.steps[node, traversal.IS_PLANAR]) == 1
    c = data.coefficients
    if motion.planar_columns.shape[0] > 0:
        destination = j
        if motion.recursive:
            destination -= int(motion.steps[node, traversal.START])
        motion.planar_columns[world, node, destination] = planar_velocity_column(
            data.samples,
            planar_components(data.xi),
            left,
            right,
            False,
            wp.vec3d(c[0], c[1], c[2]),
        )
        return
    column = strain_increment_velocity_column(
        data.samples, data.xi, left, right, False, planar, wp.vec3d(c[0], c[1], c[2]), c
    )
    if motion.recursive:
        j -= int(motion.steps[node, traversal.START])
    store_column(motion, world, node, j, column)


@wp.kernel
def evaluate_strain_columns_cuda_kernel(
    motion: MotionWorkspace, packed: wp.array2d[wp.float64]
) -> None:
    """Evaluate independent velocity columns across the group's worlds.

    Args:
        motion: Shared motion workspace.
        packed: World parameters.

    Returns:
        None. Launch over active strain columns and worlds.
    """
    task, world = wp.tid()
    evaluate_strain_column_cuda(motion, packed, task, world)
