"""Evaluate frame pose, tangent columns and origin acceleration together."""

import numpy as np
import warp as wp

from ....model import Frame, Model
from ...arrays import Parameters, State
from .. import commands as submit
from ..math.spatial import angular_part, linear_part
from .kinematics import MotionWorkspace, eval_frame_motion, point_column
from .queries import launch_pack_operands
from .workspace import _allocate_workspace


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
    node = motion.targets[0]
    frame = motion.poses[w, node]
    speed = point_column(frame.velocity, frame.position)
    acceleration = point_column(frame.bias_acceleration, frame.position)
    linear = linear_part(acceleration) + wp.cross(
        angular_part(speed), linear_part(speed)
    )
    for i in range(3):
        pose[w, i, 3] = wp.where(valid, frame.position[i], wp.float64(wp.nan))
        for j in range(3):
            pose[w, i, j] = frame.rotation[i, j]
        velocity[w, i] = speed[i]
        velocity[w, i + 3] = speed[i + 3]
        bias[w, i] = acceleration[i]
        bias[w, i + 3] = wp.where(valid, linear[i], wp.float64(wp.nan))
    for j in range(count):
        column = point_column(motion.motion_columns[w, node, j], frame.position)
        index = j
        if count < jacobian.shape[2]:
            index = indices[j]
        for i in range(6):
            jacobian[w, i, index] = column[i]


def frame_response(
    params: Parameters,
    state: State,
    frame: Frame,
    model: Model | None = None,
    *,
    compute_bias: bool = True,
    world_batch: submit.WorldBatch | None = None,
) -> tuple[wp.array, wp.array, wp.array, wp.array]:
    """Reuse a stream-local frame layout for all quantities at an attachment.

    Args:
        params: Physical parameters.
        state: Current configuration and velocity.
        frame: One material point per world.
        model: Owner of the frame in a heterogeneous batch.
        compute_bias: Propagate motion for acceleration equations.
        world_batch: Optional ordered kernel launches for the same worlds.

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
    if key not in local.frame_responses:
        workspace = _allocate_workspace(
            runtime, "jacobian", target=frame, only_model=model
        )
        local.frame_responses[key] = workspace.groups[model]
    group = local.frame_responses[key]
    launch_pack_operands(group, params, state, None)
    worlds = len(runtime.groups[model])
    dofs = model.num_generalized_velocities
    pose = wp.empty((worlds, 3, 4), dtype=wp.float64, device=runtime.device)
    columns = wp.empty((worlds, 6, dofs), dtype=wp.float64, device=runtime.device)
    bias = wp.empty((worlds, 6), dtype=wp.float64, device=runtime.device)
    velocity = wp.empty_like(bias)
    if group.motion_workspace.strain_basis.components.shape[0] < dofs:
        submit.zero(columns)
    configurations = submit.current_tables().frame_configurations
    configuration = None
    if configurations is not None:
        if key not in configurations:
            width = group.motion_workspace.strain_basis.components.shape[0]
            width += model.num_generalized_coordinates - dofs
            configurations[key] = wp.empty(
                (worlds, width), dtype=wp.float64, device=runtime.device
            )
        configuration = configurations[key]
    inputs = [
        group.motion_workspace,
        group.packed_params,
        group.config_start + model.num_generalized_coordinates - dofs,
        group.dof_indices,
        configuration,
        compute_bias,
    ]
    outputs = [pose, columns, velocity, bias]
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
