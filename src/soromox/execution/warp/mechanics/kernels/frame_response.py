"""Evaluate frame pose, tangent columns and origin acceleration together."""

import warp as wp

from ...math.spatial import Vec6d, angular_part, linear_part
from ..kinematics import (
    Motion,
    MotionWorkspace,
    point_column,
    reference_origin,
)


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
