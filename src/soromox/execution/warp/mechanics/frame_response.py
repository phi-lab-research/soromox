"""Evaluate frame pose, tangent columns and origin acceleration together."""

import numpy as np
import warp as wp

from ....model import Frame, Model
from ...arrays import Parameters, State
from .. import commands as submit
from ..math.spatial import Vec6d, angular_part, linear_part
from .kernels.motion import (
    compose_cuda_node_pose,
    initialize_motion_root,
)
from .kinematics import (
    Motion,
    MotionWorkspace,
    active_columns,
    eval_frame_motion,
    point_column,
    reference_origin,
    transport,
)
from .queries import launch_cuda_increments, launch_pack_operands
from .workspace import _allocate_workspace, _MechanicsBuffers


@wp.func
def frame_velocity_and_bias(frame: Motion) -> tuple[Vec6d, Vec6d]:
    """Shift spatial rates and convective acceleration to the frame origin.

    Args:
        frame: World motion of the attachment.

    Returns:
        Angular and linear velocity and bias acceleration in world axes.
    """
    speed = point_column(frame.velocity, frame.position)
    acceleration = point_column(frame.bias_acceleration, frame.position)
    correction = wp.cross(angular_part(speed), linear_part(speed))
    for i in range(3):
        acceleration[i + 3] += correction[i]
    return speed, acceleration


@wp.func
def frame_jacobian_column(
    motion: MotionWorkspace,
    world: int,
    node: int,
    sources: wp.array2d[int],
    column: int,
) -> Vec6d:
    """Read one velocity column at a frame origin from dense or compact storage.

    Args:
        motion: Composed traversal.
        world: Local world index.
        node: Frame target, zero for the fixed world.
        sources: Recursive source node and local slot per velocity.
        column: Generalized velocity index.

    Returns:
        Angular and linear velocity for unit speed, zero for unrelated branches.
    """
    source = node
    slot = column
    if node > 0 and motion.recursive:
        source = sources[column, 0]
        slot = sources[column, 1]
    if source > 0:
        return point_column(
            motion.motion_columns[world, source, slot],
            motion.poses[world, node].position,
        )
    return Vec6d()


@wp.func
def _write_frame_motion(
    w: int,
    motion: MotionWorkspace,
    node: int,
    valid: bool,
    pose: wp.array3d[wp.float64],
    velocity: wp.array2d[wp.float64],
    bias: wp.array2d[wp.float64],
) -> wp.vec3d:
    """Shift the composed spatial motion to the frame origin.

    Args:
        w: Local world index.
        motion: Composed traversal.
        node: Target pose index.
        valid: Whether the motion evaluation succeeded.
        pose: Rotation and translation rows.
        velocity: Angular and origin velocity.
        bias: Angular and origin acceleration at zero generalized acceleration.

    Returns:
        Frame origin for shifting the Jacobian columns.
    """
    frame = motion.poses[w, node]
    speed, acceleration = frame_velocity_and_bias(frame)
    linear = linear_part(acceleration)
    position = frame.position + reference_origin(motion, w)
    for i in range(3):
        pose[w, i, 3] = wp.where(valid, position[i], wp.float64(wp.nan))
        for j in range(3):
            pose[w, i, j] = frame.rotation[i, j]
        velocity[w, i] = speed[i]
        velocity[w, i + 3] = speed[i + 3]
        bias[w, i] = acceleration[i]
        bias[w, i + 3] = wp.where(valid, linear[i], wp.float64(wp.nan))
    return frame.position


@wp.func
def _write_frame_response(
    w: int,
    motion: MotionWorkspace,
    indices: wp.array[int],
    column_node: int,
    valid: bool,
    pose: wp.array3d[wp.float64],
    jacobian: wp.array3d[wp.float64],
    velocity: wp.array2d[wp.float64],
    bias: wp.array2d[wp.float64],
) -> None:
    """Express the target motion and its Jacobian at the frame origin.

    Args:
        w: Local world index.
        motion: Composed frame motion.
        indices: Full velocity columns for a compact path.
        column_node: Node holding the accumulated spatial columns.
        valid: Whether every increment on the path was valid.
        pose: Rotation and translation rows.
        jacobian: Angular and point velocity columns.
        velocity: Angular and origin velocity.
        bias: Angular and origin acceleration at zero generalized acceleration.

    Returns:
        None. Scatter compact columns and store the frame outputs.
    """
    count = motion.strain_basis.components.shape[0]
    node = motion.targets[0]
    position = _write_frame_motion(w, motion, node, valid, pose, velocity, bias)
    for j in range(count):
        column = point_column(motion.motion_columns[w, column_node, j], position)
        index = j
        if count < jacobian.shape[2]:
            index = indices[j]
        for i in range(6):
            jacobian[w, i, index] = column[i]


@wp.kernel(enable_backward=False)
def _compose_frame_response_cuda_kernel(
    motion: MotionWorkspace,
    indices: wp.array[int],
    increment_valid: wp.array2d[int],
    compute_bias: bool,
    pose: wp.array3d[wp.float64],
    jacobian: wp.array3d[wp.float64],
    velocity: wp.array2d[wp.float64],
    bias: wp.array2d[wp.float64],
) -> None:
    """Compose one path of independently evaluated increments per world.

    Args:
        motion: Local poses and velocity columns for the target path.
        indices: Full velocity columns for a compact path.
        increment_valid: One flag per increment and world.
        compute_bias: Include velocity and convective acceleration.
        pose: Rotation and translation rows.
        jacobian: Angular and point velocity columns.
        velocity: Angular and origin velocity.
        bias: Angular and origin acceleration at zero generalized acceleration.

    Returns:
        None. Write the frame outputs using the root row as column scratch.
    """
    world = wp.tid()
    initialize_motion_root(motion, world)
    valid = bool(True)  # noqa: UP018 - Warp requires a mutable loop variable.
    for node in range(1, motion.steps.shape[0]):
        if increment_valid[node - 1, world] == 0:
            valid = False
        base = motion.poses[world, node - 1]
        compose_cuda_node_pose(motion, world, node, base, compute_bias)
        # Only this increment's active coordinates contribute new columns.
        start, stop = active_columns(motion, node)
        for j in range(start, stop):
            motion.motion_columns[world, 0, j] += transport(
                base, motion.motion_columns[world, node, j]
            )
    _write_frame_response(
        world, motion, indices, 0, valid, pose, jacobian, velocity, bias
    )


@wp.kernel(enable_backward=False)
def _frame_response_kernel(
    first_world: int,
    motion: MotionWorkspace,
    packed: wp.array2d[wp.float64],
    offset: int,
    indices: wp.array[int],
    configuration: wp.array2d[wp.float64],
    compute_bias: bool,
    pose: wp.array3d[wp.float64],
    jacobian: wp.array3d[wp.float64],
    velocity: wp.array2d[wp.float64],
    bias: wp.array2d[wp.float64],
) -> None:
    """Propagate one target through the frame traversal.

    Args:
        first_world: Start of the assigned range.
        motion: Traversal and private motion storage.
        packed: Physical fields and state.
        offset: Start of the velocity aligned configuration.
        indices: Full velocity columns for a compact traversal.
        configuration: Last valid projected coordinates within this rollout.
        compute_bias: Include velocity and convective acceleration.
        pose: Rotation and translation rows.
        jacobian: Angular and point velocity columns.
        velocity: Angular and origin velocity.
        bias: Angular and origin acceleration at zero generalized acceleration.

    Returns:
        None. Write the outputs for each world.
    """
    w = first_world + wp.tid()
    count = motion.strain_basis.components.shape[0]
    # Parameters are immutable within a rollout. Compare the actual local
    # coordinates to handle rejected steps, intermediate stages and events.
    width = configuration.shape[1]
    first = offset + count - width
    reuse = compute_bias and width > 0
    if reuse:
        for j in range(width):
            if configuration[w, j] != packed[w, first + j]:
                reuse = False
                break
    valid = eval_frame_motion(
        motion, packed, w, offset, count, True, compute_bias, reuse
    )
    if not reuse:
        for j in range(width):
            configuration[w, j] = wp.where(
                valid, packed[w, first + j], wp.float64(wp.nan)
            )
    _write_frame_response(
        w, motion, indices, motion.targets[0], valid, pose, jacobian, velocity, bias
    )


@wp.kernel(enable_backward=False)
def _gather_frame_response_kernel(
    first_world: int,
    motion: MotionWorkspace,
    node: int,
    sources: wp.array2d[int],
    codes: wp.array[int],
    pose: wp.array3d[wp.float64],
    jacobian: wp.array3d[wp.float64],
    velocity: wp.array2d[wp.float64],
    bias: wp.array2d[wp.float64],
) -> None:
    """Read a closure frame from the dynamics evaluation at the same state.

    Args:
        first_world: Offset of the current world partition.
        motion: Composed dynamics nodes and spatial columns.
        node: Frame target in the dynamics traversal.
        sources: Recursive node and local slot per velocity, absent for dense storage.
        codes: Local dynamics diagnostics.
        pose: Rotation and translation rows.
        jacobian: Full frame Jacobian in model order.
        velocity: Angular and origin velocity.
        bias: Angular and origin acceleration at zero generalized acceleration.

    Returns:
        None. Write all frame outputs, including zero columns for unrelated branches.
    """
    w = first_world + wp.tid()
    _write_frame_motion(w, motion, node, codes[w] == 0, pose, velocity, bias)
    for j in range(jacobian.shape[2]):
        column = frame_jacobian_column(motion, w, node, sources, j)
        for i in range(6):
            jacobian[w, i, j] = column[i]


def frame_response(
    params: Parameters,
    state: State,
    frame: Frame,
    model: Model | None = None,
    *,
    compute_bias: bool = True,
    world_batch: submit.WorldBatch | None = None,
    dynamics_group: _MechanicsBuffers | None = None,
) -> tuple[wp.array, wp.array, wp.array, wp.array]:
    """Reuse a stream-local frame layout for all quantities at an attachment.

    Args:
        params: Physical parameters.
        state: Current configuration and velocity.
        frame: One material point per world.
        model: Owner of the frame in a heterogeneous batch.
        compute_bias: Propagate motion for acceleration equations.
        world_batch: Optional ordered kernel launches for the same worlds.
        dynamics_group: Motion from the current free solve in this row batch.

    Returns:
        Pose rows, full Jacobian, velocity and convective acceleration in world axes.
    """
    runtime = state.runtime
    model = runtime.models[0] if model is None else model
    local = runtime._workspaces
    if not hasattr(local, "frame_responses"):
        local.frame_responses = {}
    key = (
        wp.get_stream(runtime.device) if runtime.device.is_cuda else None,
        model,
        frame,
    )
    # A world anchor cannot depend on parameters or configuration. Keep
    # immutable device data separate from moving frame workspaces.
    if frame.owner is None:
        if not hasattr(local, "world_anchors"):
            local.world_anchors = {}
        if key not in local.world_anchors:
            worlds = len(runtime.groups[model])
            poses = np.broadcast_to(
                frame.local_transform.matrix[:3], (worlds, 3, 4)
            ).copy()
            zero = wp.zeros((worlds, 6), dtype=wp.float64, device=runtime.device)
            local.world_anchors[key] = (
                wp.array(poses, dtype=wp.float64, device=runtime.device),
                wp.zeros(
                    (worlds, 6, model.num_generalized_velocities),
                    dtype=wp.float64,
                    device=runtime.device,
                ),
                zero,
                zero,
            )
        return local.world_anchors[key]
    worlds = len(runtime.groups[model])
    dofs = model.num_generalized_velocities
    pose = wp.empty((worlds, 3, 4), dtype=wp.float64, device=runtime.device)
    columns = wp.empty((worlds, 6, dofs), dtype=wp.float64, device=runtime.device)
    bias = wp.empty((worlds, 6), dtype=wp.float64, device=runtime.device)
    velocity = wp.empty_like(bias)
    if dynamics_group is not None and frame in dynamics_group.closure_frames:
        assert world_batch is not None
        node, sources = dynamics_group.closure_frames[frame]
        world_batch.launch(
            _gather_frame_response_kernel,
            inputs=[
                dynamics_group.motion_workspace,
                node,
                sources,
                dynamics_group.status_codes,
            ],
            outputs=[pose, columns, velocity, bias],
            block_dim=32,
        )
        return pose, columns, velocity, bias
    if key not in local.frame_responses:
        workspace = _allocate_workspace(
            runtime, "jacobian", target=frame, only_model=model
        )
        local.frame_responses[key] = workspace.groups[model]
    group = local.frame_responses[key]
    launch_pack_operands(group, params, state, None)
    motion = group.motion_workspace
    num_active_dofs = motion.strain_basis.components.shape[0]
    if num_active_dofs < dofs:
        submit.zero(columns)
    offset = group.config_start + model.num_generalized_coordinates - dofs
    outputs = [pose, columns, velocity, bias]
    if group.cuda_frame_valid is not None:
        valid = group.cuda_frame_valid
        launch_cuda_increments(
            group, offset, num_active_dofs, valid, compute_bias=compute_bias
        )
        submit.launch(
            _compose_frame_response_cuda_kernel,
            dim=worlds,
            inputs=[motion, group.dof_indices, valid, compute_bias],
            outputs=outputs,
            device=runtime.device,
            block_dim=32,
        )
        return pose, columns, velocity, bias
    configurations = submit.current_tables().frame_configurations
    configuration = None
    if configurations is not None:
        if key not in configurations:
            width = num_active_dofs + model.num_generalized_coordinates - dofs
            configurations[key] = wp.empty(
                (worlds, width), dtype=wp.float64, device=runtime.device
            )
        configuration = configurations[key]
    inputs = [
        motion,
        group.packed_params,
        offset,
        group.dof_indices,
        configuration,
        compute_bias,
    ]
    if world_batch is not None:
        world_batch.launch(
            _frame_response_kernel, inputs=inputs, outputs=outputs, block_dim=32
        )
    else:
        submit.launch_worlds(
            runtime,
            _frame_response_kernel,
            worlds,
            inputs=inputs,
            outputs=outputs,
            block_dim=32,
        )
    return pose, columns, velocity, bias
