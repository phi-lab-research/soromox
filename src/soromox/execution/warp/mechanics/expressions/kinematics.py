"""Serial increments, strain bases and frame poses in scalar expressions."""

import numpy as np

from ....mechanics import serial as s
from ...math.expressions import ExpressionGraph, cos, cross, exp_se3, positive, sin
from ...math.expressions.graph import Scalar
from ...math.expressions.spatial import (
    configuration_rate,
    normalize_configuration,
    skew_matrix,
)


def eval_strain_basis(path: s.Traversal, row: np.ndarray, f: Scalar) -> np.ndarray:
    """Evaluate the strain basis within one backbone cell.

    Args:
        path: Serial traversal with one strain component per coordinate.
        row: Cell limits, degree and column range in the traversal.
        f: Dimensionless position along the link, possibly symbolic.

    Returns:
        A six-row map from the local cell coordinates to strain increments, angular first.
    """
    n = int(row[s.DEGREE])
    start = int(row[s.START])
    x = 2 * (f * row[s.CELLS] - row[s.CELL]) - 1
    values = [1.0, x]
    for k in range(1, n):
        values.append(((2 * k + 1) * x * values[-1] - k * values[-2]) / (k + 1))
    basis = np.zeros((6, int(row[s.STOP]) - start), object)
    for j in range(start, int(row[s.STOP])):
        basis[path.components[j], j - start] = values[(j - start) % (n + 1)]
    return basis


def eval_relative_motion(
    path: s.Traversal, packed: np.ndarray, q: np.ndarray
) -> tuple[list[np.ndarray], dict[int, np.ndarray]]:
    """Compose mounts, joint motions and fourth order Magnus increments.

    Args:
        path: Traversal with shared material frame coordinates across worlds.
        packed: Symbolic parameters in traversal field order.
        q: Generalized configuration for one world.

    Returns:
        Local transforms starting with identity and the Magnus increments by node.
    """
    reduced = q[len(q) - len(path.components) :]
    poses = [np.eye(4, dtype=object)]
    increments = {}
    for i, row in enumerate(path.steps[1:], 1):
        field = int(row[s.FIELD])
        kind = row[s.KIND]
        if kind == s.FIXED:
            motion = row[s.POSE :].reshape(4, 4)
        elif kind == s.FREE:
            rotation = normalize_configuration(q)[:4]
            skew = skew_matrix(rotation[:3])
            motion = np.eye(4, dtype=object)
            motion[:3, :3] += 2 * (skew * rotation[3] + skew @ skew)
            motion[:3, 3] = q[4:7]
        elif kind == s.PLANAR:
            c, b = cos(q[0]), sin(q[0])
            motion = np.eye(4, dtype=object)
            motion[:2, :2] = [[c, -b], [b, c]]
            motion[:2, 3] = q[1:3]
        elif kind == s.BACKBONE:
            length = packed[field]
            end = path.coordinates[0, i]
            if row[s.METRIC]:
                end = end / length
            lo, hi = row[s.LOWER], row[s.UPPER]
            span = positive(end - lo) - positive(end - hi)
            h = length * span
            cell = reduced[int(row[s.START]) : int(row[s.STOP])]
            if row[s.DEGREE] == 0:
                increments[i] = (
                    packed[field + 1 : field + 7]
                    + eval_strain_basis(path, row, lo) @ cell
                ) * h
            else:
                a, b = [
                    packed[field + 1 : field + 7]
                    + eval_strain_basis(path, row, lo + span * f) @ cell
                    for f in (0.21132486540518713, 0.7886751345948129)
                ]
                bracket = np.r_[
                    cross(a[:3], b[:3]), cross(a[:3], b[3:]) + cross(a[3:], b[:3])
                ]
                increments[i] = (a + b) * (0.5 * h) + bracket * ((3**0.5 / 12) * h * h)
            motion = exp_se3(increments[i])
        else:
            xi = np.zeros(6, object)
            start = 3 if kind == s.PRISMATIC else 0
            xi[start : start + 3] = (
                packed[field : field + 3] * reduced[int(row[s.START])]
            )
            motion = exp_se3(xi)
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
    path: s.Traversal, packed: np.ndarray, q: np.ndarray
) -> list[np.ndarray]:
    """Compose the local motions in parent order.

    Args:
        path: Frame traversal.
        packed: Physical fields for one world.
        q: Generalized configuration.

    Returns:
        World poses in target order.
    """
    poses, _ = eval_relative_motion(path, packed, q)
    for i, row in enumerate(path.steps[1:], 1):
        poses[i] = poses[int(row[s.PARENT])] @ poses[i]
    return [poses[i] for i in path.targets]
