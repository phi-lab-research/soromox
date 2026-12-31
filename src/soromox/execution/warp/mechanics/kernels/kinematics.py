# ruff: noqa: UP018
"""Fused kinematics kernels for open trees."""

import warp as wp

from ....status import StatusCode
from ..kinematics import eval_frame_motion
from ..motion import MotionWorkspace, point_column

wp.set_module_options({"enable_backward": False})
_INVALID_INPUT = wp.constant(int(StatusCode.INVALID_INPUT))


@wp.kernel
def evaluate_frames_kernel(
    first_world: int,
    motion_workspace: MotionWorkspace,
    packed_params: wp.array2d[wp.float64],
    configuration_offset: int,
    num_dofs: int,
    dof_indices: wp.array[int],
    metric_grid_start: int,
    compute_columns: bool,
    result: wp.array2d[wp.float64],
    status_codes: wp.array[int],
) -> None:
    """Write poses or Jacobians for each requested node.

    Args:
        first_world: First packed row assigned to this launch.
        motion_workspace: Resolved increments and scratch.
        packed_params: Physical and state inputs.
        configuration_offset: Configuration start.
        num_dofs: Full model velocity count.
        dof_indices: Destination columns for a compact Jacobian.
        metric_grid_start: First shared interval for metric frames, or zero.
        compute_columns: Request Jacobians.
        result: Flattened native results.
        status_codes: One diagnostic per group row.

    Returns:
        None. Store results and flag invalid worlds.
    """
    world = first_world + wp.tid()
    num_active_dofs = motion_workspace.strain_basis.components.shape[0]
    valid = eval_frame_motion(
        motion_workspace,
        packed_params,
        world,
        configuration_offset,
        num_active_dofs,
        compute_columns,
        False,
        False,
        metric_grid_start,
    )
    if compute_columns and num_active_dofs < num_dofs:
        for j in range(result.shape[1]):
            result[world, j] = wp.float64(0.0)
    for i in range(motion_workspace.targets.shape[0]):
        node = motion_workspace.targets[i]
        frame = motion_workspace.poses[world, node]
        if compute_columns:
            for j in range(num_active_dofs):
                col = point_column(
                    motion_workspace.motion_columns[world, node, j], frame.position
                )
                destination = j
                if num_active_dofs < num_dofs:
                    destination = dof_indices[j]
                for k in range(6):
                    result[world, (6 * i + k) * num_dofs + destination] = col[k]
        else:
            for a in range(4):
                for b in range(4):
                    value = wp.float64(0.0)
                    if a < 3 and b < 3:
                        value = frame.rotation[a, b]
                    elif a < 3:
                        value = frame.position[a]
                    elif b == 3:
                        value = wp.float64(1.0)
                    result[world, 16 * i + 4 * a + b] = value
    for j in range(result.shape[1]):
        if not wp.isfinite(result[world, j]):
            valid = False
    status_codes[world] = wp.where(valid, 0, _INVALID_INPUT)
    if not valid:
        for j in range(result.shape[1]):
            result[world, j] = wp.float64(wp.nan)
