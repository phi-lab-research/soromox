"""Evaluate frame pose, tangent columns and origin acceleration together."""

import warp as wp

from ...kinematics import active_columns
from ...motion import MotionWorkspace, transport
from ..frame_response import _write_frame_response
from .motion import (
    compose_cuda_node_pose,
    initialize_motion_root,
)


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
