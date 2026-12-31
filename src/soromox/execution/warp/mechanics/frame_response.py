"""Evaluate frame pose, tangent columns and origin acceleration together."""

import numpy as np
import warp as wp

from ....model import Frame, Model
from ...arrays import Parameters, State
from ...mechanics.traversal import attachment_frame
from ..scheduling import commands as submit
from ..scheduling.cuda.streams import current_stream
from .cuda.queries import launch_cuda_increments
from .kernels.cuda.frame_response import _compose_frame_response_cuda_kernel
from .kernels.frame_response import (
    _write_frame_motion,
    _write_frame_response,
    frame_jacobian_column,
)
from .kinematics import eval_frame_motion
from .motion import MotionWorkspace
from .queries import launch_pack_operands
from .workspace import _allocate_workspace, _MechanicsBuffers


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
        current_stream(runtime.device),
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
            runtime,
            "jacobian",
            target=attachment_frame(frame, runtime._frame_rows.get(model)),
            only_model=model,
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
