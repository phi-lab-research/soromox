"""Parent-relative increments, strain bases and frame poses in scalar expressions."""

from dataclasses import replace

import numpy as np

from .....model import Frame
from ....mechanics import traversal
from ....runtime import ModelRuntime
from ...math.expressions import ExpressionGraph, cos, cross, positive, sin
from ...math.expressions.lie_algebra import se3
from ...math.expressions.spatial import (
    configuration_rate,
    normalize_configuration,
    skew_matrix,
)
from .strain_basis import eval_strain_basis


def joint_motion_column(row: np.ndarray, packed: np.ndarray) -> np.ndarray:
    """Form the symbolic twist of a scalar joint in its pivot frame.

    Args:
        row: Traversal row for the motion.
        packed: Physical inputs including the axis and optional pitch.

    Returns:
        Angular and linear velocity per unit coordinate rate.
    """
    field = int(row[traversal.FIELD])
    kind = row[traversal.KIND]
    column = np.zeros(6, object)
    start = 3 if kind == traversal.PRISMATIC else 0
    column[start : start + 3] = packed[field : field + 3]
    if kind == traversal.SCREW:
        column[3:] = column[:3] * packed[field + 3]
    return column


def eval_relative_motion(
    motion_traversal: traversal.Traversal, packed: np.ndarray, q: np.ndarray
) -> tuple[list[np.ndarray], dict[int, np.ndarray]]:
    """Compose mounts, joint motions and fourth order Magnus increments.

    Args:
        motion_traversal: Traversal with shared material frame coordinates across worlds.
        packed: Symbolic parameters in traversal field order.
        q: Generalized configuration for one world.

    Returns:
        Local transforms starting with identity and the Magnus increments by node.
    """
    aligned_q = q[len(q) - len(motion_traversal.strain_basis.components) :]
    poses = [np.eye(4, dtype=object)]
    increments = {}
    for i, row in enumerate(motion_traversal.steps[1:], 1):
        field = int(row[traversal.FIELD])
        kind = row[traversal.KIND]
        if kind == traversal.FIXED:
            motion = row[traversal.POSE : traversal.COEFFICIENT_START].reshape(4, 4)
        elif kind == traversal.FREE:
            rotation = normalize_configuration(q)[:4]
            skew = skew_matrix(rotation[:3])
            motion = np.eye(4, dtype=object)
            motion[:3, :3] += 2 * (skew * rotation[3] + skew @ skew)
            motion[:3, 3] = q[4:7]
        elif kind == traversal.PLANAR:
            c, b = cos(q[0]), sin(q[0])
            motion = np.eye(4, dtype=object)
            motion[:2, :2] = [[c, -b], [b, c]]
            motion[:2, 3] = q[1:3]
        elif kind == traversal.BACKBONE:
            length = packed[field]
            end = motion_traversal.reference_abscissas[0, i]
            if row[traversal.IS_ABSOLUTE_ABSCISSA]:
                end = end / length
            lo, hi = row[traversal.LOWER], row[traversal.UPPER]
            span = positive(end - lo) - positive(end - hi)
            h = length * span
            cell = aligned_q[int(row[traversal.START]) : int(row[traversal.STOP])]
            if not row[traversal.IS_VARIABLE_STRAIN]:
                increments[i] = (
                    packed[field + 1 : field + 7]
                    + eval_strain_basis(motion_traversal, row, lo, length) @ cell
                ) * h
            else:
                a, b = [
                    packed[field + 1 : field + 7]
                    + eval_strain_basis(
                        motion_traversal, row, lo + span * f, length, slot
                    )
                    @ cell
                    for slot, f in enumerate((0.21132486540518713, 0.7886751345948129))
                ]
                bracket = np.r_[
                    cross(a[:3], b[:3]), cross(a[:3], b[3:]) + cross(a[3:], b[:3])
                ]
                increments[i] = (a + b) * (0.5 * h) + bracket * ((3**0.5 / 12) * h * h)
            motion = se3.exp(increments[i])
        else:
            xi = joint_motion_column(row, packed) * aligned_q[int(row[traversal.START])]
            motion = se3.exp(xi)
        poses.append(motion)
    return poses, increments


def eval_frame_jacobian(
    graph: ExpressionGraph, pose: np.ndarray, q: np.ndarray, num_dofs: int
) -> np.ndarray:
    """Convert variations of a target pose into a geometric Jacobian.

    Args:
        graph: Owner of the symbolic pose and configuration.
        pose: Homogeneous transform from target to world.
        q: Generalized configuration in storage order.
        num_dofs: Velocity width, excluding the extra quaternion coordinate.

    Returns:
        A (6, nv) matrix mapping generalized velocities to world angular
        velocity and target origin velocity, in rad/s and m/s respectively.
    """
    result = np.empty((6, num_dofs), object)
    for i, seed in enumerate(np.eye(num_dofs)):
        variation = graph.jvp(q, pose, tangent=configuration_rate(q, seed))
        spin = variation[:3, :3] @ pose[:3, :3].T
        result[:3, i] = spin[[2, 0, 1], [1, 2, 0]]
        result[3:, i] = variation[:3, 3]
    return result


def eval_frame_poses(
    motion_traversal: traversal.Traversal, packed: np.ndarray, q: np.ndarray
) -> list[np.ndarray]:
    """Compose the local motions in parent order.

    Args:
        motion_traversal: Frame traversal.
        packed: Physical fields for one world.
        q: Generalized configuration.

    Returns:
        World poses in target order.
    """
    poses, _ = eval_relative_motion(motion_traversal, packed, q)
    for i, row in enumerate(motion_traversal.steps[1:], 1):
        poses[i] = poses[int(row[traversal.PARENT])] @ poses[i]
    return [poses[i] for i in motion_traversal.targets]


def pack_traversal(
    graph: ExpressionGraph, motion_traversal: traversal.Traversal, params: dict
) -> np.ndarray:
    """Bind world samples and pack the physical inputs.

    Args:
        graph: Expression recording.
        motion_traversal: New motion traversal to bind.
        params: Symbolic physical parameters.

    Returns:
        Physical fields in traversal order.
    """
    motion_traversal.reference_abscissas = graph.sample(
        motion_traversal.reference_abscissas
    )[None]
    if len(motion_traversal.strain_basis.samples) > 1:
        motion_traversal.strain_basis = replace(
            motion_traversal.strain_basis,
            samples=graph.sample(motion_traversal.strain_basis.samples)[None],
        )
    packed = np.concatenate([params[k].ravel() for k in motion_traversal.fields])
    return packed


def attachment_pose(
    runtime: ModelRuntime,
    graph: ExpressionGraph,
    params: dict,
    q: np.ndarray,
    frame: Frame,
) -> np.ndarray:
    """Record a frame pose for a single attachment.

    Args:
        runtime: Runtime of the model group.
        graph: Scalar expression recording.
        params: Symbolic parameter fields.
        q: Configuration.
        frame: Selected attachment.

    Returns:
        World transform of the attachment.
    """
    model = runtime.models[0]
    rows = runtime._frame_rows.get(model)
    path = traversal.kinematics(
        model, runtime.num_worlds, traversal.attachment_frame(frame, rows), rows
    )
    packed = pack_traversal(graph, path, params)
    return eval_frame_poses(path, packed, q)[0]
