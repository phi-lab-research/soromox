# ruff: noqa: UP018
"""Independent local motion followed by ordered spatial composition."""

from typing import Any

import warp as wp

from .....mechanics import traversal
from .....status import StatusCode
from ....math.spatial import Vec6d, planar_components
from ...assembly import (
    DynamicsWorkspace,
    eval_site_mass_properties,
    initialize_armature_and_passive_terms,
    match_projection,
)
from ...kinematics import (
    active_columns,
    eval_increment,
    eval_planar_increment,
    planar_velocity_column,
    sample_strain_column,
    strain_increment_velocity_column,
)
from ...links import eval_link_motion
from ...mechanical_properties import update_cached_params
from ...motion import (
    MotionWorkspace,
    SpatialMotion,
    column_count,
    compose,
    load_column,
    load_motion,
    store_column,
    store_motion,
    transport,
)
from ..operands import pack_operand_block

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

    identity = SpatialMotion()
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
    # Every input belongs to exactly one increment, including fields that
    # have no active motion column in this configuration.
    j = int(index)
    while j < packed_params.shape[1]:
        if not wp.isfinite(packed_params[world, j]):
            ok = False
        j += valid.shape[0]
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
    base: SpatialMotion,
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
        motion_workspace.planar_poses[world, node] = compose(
            motion_workspace.planar_poses[world, parent],
            motion_workspace.planar_poses[world, node],
            compute_bias_acceleration,
        )
        return
    local = load_motion(motion_workspace, world, node)
    current = compose(base, local, compute_bias_acceleration)
    store_motion(motion_workspace, world, node, current)


@wp.func
def initialize_motion_root(
    motion_workspace: MotionWorkspace, world: int, clear_root_columns: bool = True
) -> None:
    """Set the world pose to identity and clear its velocity columns.

    Args:
        motion_workspace: Reusable motion buffers.
        world: Local world index.
        clear_root_columns: Clear here unless column workers own the root.

    Returns:
        None. Initialize node zero before composing local increments.
    """
    root = SpatialMotion()
    root.rotation = wp.diag(wp.vec3d(wp.float64(1.0)))
    store_motion(motion_workspace, world, 0, root)
    if clear_root_columns:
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
    clear_root_columns: bool = True,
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
        clear_root_columns: Clear the root here for a recursive sweep.

    Returns:
        Whether the inputs, joint parameters and increments are valid.
    """
    initialize_motion_root(motion_workspace, world, clear_root_columns)
    match_projection(
        dynamics_workspace, packed_params, world, configuration_offset, num_dofs
    )
    ok = initialize_armature_and_passive_terms(
        dynamics_workspace, packed_params, world, configuration_offset, num_dofs, True
    )
    if valid.shape[0] == 0:
        for j in range(packed_params.shape[1]):
            if not wp.isfinite(packed_params[world, j]):
                ok = False
    for index in range(valid.shape[0]):
        if valid[index, world] == 0:
            ok = False
    return ok


@wp.func
def _compose_pose(
    motion_workspace: MotionWorkspace, world: int, node: int, compute_bias: bool
) -> None:
    """Compose a single pose whose parent is ready.

    Args:
        motion_workspace: Increments and parent poses.
        world: Local world index.
        node: Child node.
        compute_bias: Include the velocity and convective acceleration.

    Returns:
        None. Overwrite the relative motion with the world motion.
    """
    parent = int(motion_workspace.steps[node, traversal.PARENT])
    base = SpatialMotion()
    if motion_workspace.planar_poses.shape[0] == 0:
        base = load_motion(motion_workspace, world, parent)
    compose_cuda_node_pose(
        motion_workspace,
        world,
        node,
        base,
        compute_bias,
    )


@wp.func
def _compose_poses(
    motion_workspace: MotionWorkspace, world: int, count: int, compute_bias: bool
) -> None:
    """Accumulate parent ordered increments, retaining the previous spatial pose.

    Args:
        motion_workspace: Relative increments and output poses.
        world: Local row.
        count: Number of internal nodes.
        compute_bias: Include convective acceleration.

    Returns:
        None. Store each composed pose for subsequent columns.
    """
    previous = int(0)
    base = SpatialMotion()
    base.rotation = wp.diag(wp.vec3d(wp.float64(1.0)))
    for index in range(count):
        node = index + 1
        if motion_workspace.terminal_nodes.shape[0] > 0:
            node = motion_workspace.internal_nodes[index]
        if motion_workspace.planar_poses.shape[0] > 0:
            _compose_pose(motion_workspace, world, node, compute_bias)
        else:
            parent = int(motion_workspace.steps[node, traversal.PARENT])
            if parent != previous:
                base = motion_workspace.poses[world, parent]
            base = compose(base, motion_workspace.poses[world, node], compute_bias)
            motion_workspace.poses[world, node] = base
            previous = node


@wp.func
def compose_block_poses(
    steps: wp.array2d[wp.float64],
    poses: wp.array2d[Any],
    world: int,
    compute_bias: bool,
) -> None:
    """Propagate poses for one planar or spatial block during initialization.

    Args:
        steps: Parent ordered increments with the identity at node zero.
        poses: Relative poses and rates in the block's native representation.
        world: Local world index.
        compute_bias: Include velocity and bias acceleration.

    Returns:
        None. Store composed poses for subsequent column transport.
    """
    current = poses[world, 1]
    for node in range(2, steps.shape[0]):
        parent = int(steps[node, traversal.PARENT])
        if parent == 0:
            current = poses[world, node]
        else:
            if parent != node - 1:
                current = poses[world, parent]
            current = compose(current, poses[world, node], compute_bias)
            poses[world, node] = current


@wp.func
def _transport_block_column(
    steps: wp.array2d[wp.float64],
    poses: wp.array2d[Any],
    columns: wp.array3d[Any],
    world: int,
    column: int,
    has_fixed_transforms: bool,
) -> None:
    """Carry a complete velocity column along an independent block.

    Args:
        steps: Parent indices in traversal order.
        poses: Composed planar or spatial poses.
        columns: Full local columns at each moving node.
        world: Local world index.
        column: Local velocity index.
        has_fixed_transforms: Inherit columns at increments without local motion.

    Returns:
        None. Restore the parent at forks and store each composed column.
    """
    if has_fixed_transforms:
        # Fixed increments have no local column. Restore the parent at
        # forks, including the zero column at the identity root.
        value = columns[world, 0, column]
        for node in range(1, steps.shape[0]):
            parent = int(steps[node, traversal.PARENT])
            if parent != node - 1:
                value = columns[world, parent, column]
            if int(steps[node, traversal.KIND]) != traversal.FIXED:
                value += transport(poses[world, parent], columns[world, node, column])
            columns[world, node, column] = value
        return

    value = columns[world, 1, column]
    for node in range(2, steps.shape[0]):
        parent = int(steps[node, traversal.PARENT])
        if parent == 0:
            value = columns[world, node, column]
        else:
            if parent != node - 1:
                value = columns[world, parent, column]
            value += transport(poses[world, parent], columns[world, node, column])
            columns[world, node, column] = value


@wp.func
def compose_block_column(
    motion_workspace: MotionWorkspace,
    world: int,
    column: int,
    has_fixed_transforms: bool,
) -> None:
    """Compose a velocity column using its native boundary dimension.

    Args:
        motion_workspace: Completed block poses and local velocity columns.
        world: Local world index.
        column: Unshifted local velocity index.
        has_fixed_transforms: Whether the traversal includes fixed increments.

    Returns:
        None. Write one column across the block.
    """
    if motion_workspace.planar_poses.shape[0] > 0:
        _transport_block_column(
            motion_workspace.steps,
            motion_workspace.planar_poses,
            motion_workspace.planar_columns,
            world,
            column,
            has_fixed_transforms,
        )
    else:
        _transport_block_column(
            motion_workspace.steps,
            motion_workspace.poses,
            motion_workspace.motion_columns,
            world,
            column,
            has_fixed_transforms,
        )


@wp.kernel
def compose_block_columns_cuda_kernel(
    motion_workspace: MotionWorkspace, has_fixed_transforms: bool
) -> None:
    """Transport independent motion columns across a single layout.

    Args:
        motion_workspace: Completed poses and local velocity columns.
        has_fixed_transforms: Whether the traversal includes fixed increments.

    Returns:
        None. Store each accumulated column in traversal order.
    """
    column, world = wp.tid()
    compose_block_column(motion_workspace, world, column, has_fixed_transforms)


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
        False,
    )
    count = (
        motion_workspace.steps.shape[0] - 1 - motion_workspace.terminal_nodes.shape[0]
    )
    compute_bias = (
        not dynamics_workspace.inertia_only and not dynamics_workspace.gravity_only
    )
    _compose_poses(motion_workspace, world, count, compute_bias)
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
def _compose_column(
    motion_workspace: MotionWorkspace, world: int, node: int, column_index: int
) -> None:
    """Compose one column after its parent pose and column are ready.

    Args:
        motion_workspace: Motion and Jacobian storage.
        world: Local world row.
        node: Child node.
        column_index: Generalized velocity index.

    Returns:
        None. Write the column about the world origin.
    """
    parent = int(motion_workspace.steps[node, traversal.PARENT])
    start, stop = active_columns(motion_workspace, node)
    if motion_workspace.planar_columns.shape[0] > 0:
        value = motion_workspace.planar_columns[world, parent, column_index]
        if start <= column_index and column_index < stop:
            value += transport(
                motion_workspace.planar_poses[world, parent],
                motion_workspace.planar_columns[world, node, column_index],
            )
        motion_workspace.planar_columns[world, node, column_index] = value
        return
    column = load_column(motion_workspace, world, parent, column_index)
    if start <= column_index and column_index < stop:
        column += transport(
            load_motion(motion_workspace, world, parent),
            load_column(motion_workspace, world, node, column_index),
        )
    store_column(motion_workspace, world, node, column_index, column)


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

    store_column(motion_workspace, world, 0, column_index, Vec6d())
    count = (
        motion_workspace.steps.shape[0] - 1 - motion_workspace.terminal_nodes.shape[0]
    )
    for index in range(count):
        node = index + 1
        if motion_workspace.terminal_nodes.shape[0] > 0:
            node = motion_workspace.internal_nodes[index]
        _compose_column(motion_workspace, world, node, column_index)


@wp.func
def compose_terminal_motion_cuda(
    motion_workspace: MotionWorkspace,
    world: int,
    terminal: int,
    component: int,
    compute_bias: bool,
) -> None:
    """Compose an independent leaf with no outgoing dependencies.

    Args:
        motion_workspace: Parent motions and local increments.
        world: Local world index.
        terminal: Index in the terminal node list.
        component: Zero for pose and rates, otherwise the column plus one.
        compute_bias: Include velocity and convective acceleration.

    Returns:
        None. Pose and column workers write disjoint destinations.
    """
    node = motion_workspace.terminal_nodes[terminal]
    if component == 0:
        _compose_pose(motion_workspace, world, node, compute_bias)
    else:
        _compose_column(motion_workspace, world, node, component - 1)


@wp.kernel
def compose_terminal_motion_cuda_kernel(
    motion_workspace: MotionWorkspace, compute_bias: bool
) -> None:
    """Compose all independent poses and velocity columns.

    Args:
        motion_workspace: Dense buffers after parent composition.
        compute_bias: Propagate velocities and bias accelerations.

    Returns:
        None. Populate the remaining motion rows before projection.
    """
    terminal, component, world = wp.tid()
    compose_terminal_motion_cuda(
        motion_workspace, world, terminal, component, compute_bias
    )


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
    motion_workspace: MotionWorkspace,
    packed_params: wp.array2d[wp.float64],
    task: int,
    world: int,
) -> None:
    """Evaluate a disjoint local velocity column from shared Magnus samples.

    Args:
        motion_workspace: Traversal and column storage.
        packed_params: Physical parameters in local world order.
        task: Index into the variable strain column table.
        world: Local world index.

    Returns:
        None. Store the column before composing parent motion.
    """
    item = motion_workspace.strain_columns[task]
    node = item[0]
    j = item[1]
    data = motion_workspace.strain_increments[item[2], world]
    left, right = sample_strain_column(
        motion_workspace, packed_params, world, node, j, data.samples, False
    )
    planar = int(motion_workspace.steps[node, traversal.IS_PLANAR]) == 1
    c = data.coefficients
    if motion_workspace.planar_columns.shape[0] > 0:
        destination = j
        if motion_workspace.recursive:
            destination -= int(motion_workspace.steps[node, traversal.START])
        motion_workspace.planar_columns[world, node, destination] = (
            planar_velocity_column(
                data.samples,
                planar_components(data.xi),
                left,
                right,
                False,
                wp.vec3d(c[0], c[1], c[2]),
            )
        )
        return
    column = strain_increment_velocity_column(
        data.samples, data.xi, left, right, False, planar, wp.vec3d(c[0], c[1], c[2]), c
    )
    if motion_workspace.recursive:
        j -= int(motion_workspace.steps[node, traversal.START])
    store_column(motion_workspace, world, node, j, column)


@wp.kernel
def evaluate_strain_columns_cuda_kernel(
    motion_workspace: MotionWorkspace, packed_params: wp.array2d[wp.float64]
) -> None:
    """Evaluate independent velocity columns across the group's worlds.

    Args:
        motion_workspace: Shared motion workspace.
        packed_params: World parameters.

    Returns:
        None. Launch over active strain columns and worlds.
    """
    task, world = wp.tid()
    evaluate_strain_column_cuda(motion_workspace, packed_params, task, world)


@wp.func
def propagate_planar_node(
    packed_params: wp.array2d[wp.float64],
    configuration_offset: int,
    num_dofs: int,
    motion_workspace: MotionWorkspace,
    world: int,
    node: int,
) -> bool:
    """Advance directly from the root to one planar mass site.

    Args:
        packed_params: Physical fields, configuration and velocity.
        configuration_offset: First configuration column.
        num_dofs: Width of the velocity vector.
        motion_workspace: Parent poses and their velocity columns.
        world: Row in this layout.
        node: Destination in the backbone traversal.

    Returns:
        Whether strain and rotation are valid.
    """
    samples, left_rate, right_rate, valid = eval_link_motion(
        motion_workspace.steps,
        motion_workspace.strain_basis,
        packed_params,
        world,
        node,
        configuration_offset,
        motion_workspace.reference_abscissas[world, node],
        configuration_offset + num_dofs,
        True,
    )
    return (
        eval_planar_increment(
            motion_workspace,
            packed_params,
            world,
            node,
            int(motion_workspace.steps[node, traversal.PARENT]),
            num_dofs,
            samples,
            left_rate,
            right_rate,
            True,
            True,
            False,
            False,
        )
        and valid
    )


@wp.func_native("""
#ifdef __CUDA_ARCH__
__syncwarp();
#endif
""")
def _sync_packed_inputs() -> None:
    """Publish all packed input fields before reading them.

    Returns:
        None. The entire hardware warp participates.
    """
    ...


@wp.kernel
def pack_planar_inputs_cuda_kernel(
    world_ids: wp.array[int],
    fields: wp.array[Any],
    q: wp.array2d[Any],
    v: wp.array2d[Any],
    configuration_offset: int,
    motion_workspace: MotionWorkspace,
    dynamics_workspace: DynamicsWorkspace,
    dof_indices: wp.array[int],
    increment_validity: wp.array2d[int],
    packed_params: wp.array2d[wp.float64],
    status_codes: wp.array[int],
) -> None:
    """Pack and validate a planar query before independent site projection.

    Args:
        world_ids: Runtime world indices for this layout.
        fields: Bound physical fields.
        q: Generalized coordinates.
        v: Generalized velocities.
        configuration_offset: First configuration column.
        motion_workspace: Root pose and velocity columns.
        dynamics_workspace: Material and passive force buffers.
        dof_indices: Optional column selection for the common gather operation.
        increment_validity: Empty for sites that validate motion during projection.
        packed_params: Packed fields for the mass site workers.
        status_codes: Per world diagnostics.

    Returns:
        None. Refresh root motion, physical properties and validity.
    """
    thread = wp.tid()
    world = thread // 32
    lane = thread % 32
    num_dofs = v.shape[1]
    for index in range(lane, fields.shape[0] + 3, 32):
        pack_operand_block(
            world,
            index,
            world_ids,
            fields,
            q,
            v,
            v,
            False,
            True,
            configuration_offset,
            dof_indices,
            num_dofs,
            packed_params,
        )
    _sync_packed_inputs()
    if lane == 0:
        valid = initialize_cuda_motion(
            packed_params,
            configuration_offset,
            num_dofs,
            motion_workspace,
            dynamics_workspace,
            increment_validity,
            world,
        )
        update_cached_params(dynamics_workspace, packed_params, world)
        status_codes[world] = wp.where(valid, 0, _INVALID_INPUT)
