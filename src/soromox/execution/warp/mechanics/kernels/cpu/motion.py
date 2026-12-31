# ruff: noqa: UP018

"""Warp CPU kernels for motion."""

import warp as wp

from ...kinematics import (
    MotionWorkspace,
    eval_frame_motion,
)
from ...recursive import (
    _INVALID,
    RecursiveFactors,
    _clear_column_padding,
    accumulate_columns,
)

wp.set_module_options({"enable_backward": False})


@wp.kernel(enable_backward=False)
def evaluate_projection_motion_cpu_kernel(
    first_world: int,
    motion_workspace: MotionWorkspace,
    packed_params: wp.array2d[wp.float64],
    configuration_offset: int,
    num_dofs: int,
    factors: RecursiveFactors,
    status_codes: wp.array[int],
) -> None:
    """Compose the trial positions and columns for CPU projection.

    Args:
        first_world: First row assigned to the worker.
        motion_workspace: Dynamics traversal containing the closure frames.
        packed_params: Physical fields and current projection iterate.
        configuration_offset: Velocity aligned offset of the configuration.
        num_dofs: Generalized velocity width.
        factors: Column prefix schedule, empty for dense storage.
        status_codes: Local validity for row assembly and subsequent factorization.

    Returns:
        None. Write the poses, columns and diagnostics for this iterate.
    """
    world = first_world + wp.tid()
    if motion_workspace.recursive:
        _clear_column_padding(motion_workspace, world)
    valid = eval_frame_motion(
        motion_workspace,
        packed_params,
        world,
        configuration_offset,
        num_dofs,
        True,
        False,
    )
    if motion_workspace.recursive:
        for j in range(factors.column_prefixes.shape[0]):
            accumulate_columns(motion_workspace, factors, world, j)
    status_codes[world] = wp.where(valid, 0, _INVALID)
