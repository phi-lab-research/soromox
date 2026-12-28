"""Serial increments, strain bases and frame poses in scalar expressions."""

import numpy as np

from ....mechanics import traversal
from ...math.expressions import ExpressionGraph, cos, cross, exp_se3, positive, sin
from ...math.expressions.graph import Scalar
from ...math.expressions.spatial import (
    configuration_rate,
    normalize_configuration,
    skew_matrix,
)


def eval_strain_basis(
    path: traversal.Traversal,
    row: np.ndarray,
    f: Scalar,
    length: Scalar,
    slot: int = traversal.END,
) -> np.ndarray:
    """Evaluate the strain basis within one backbone cell.

    Args:
        path: Serial traversal with one strain component per coordinate.
        row: Cell limits, degree and column range in the traversal.
        f: Dimensionless position along the link, possibly symbolic.
        length: Reference link length in meters.
        slot: Left or right integration sample, or the material endpoint.

    Returns:
        A six-row map from the local cell coordinates to strain increments, angular first.
    """
    start = int(row[traversal.START])
    width = int(row[traversal.STOP]) - start
    basis = np.zeros((6, width), object)
    offset = int(row[traversal.SAMPLE_START])
    if offset >= 0:
        values = path.basis_samples[0, offset : offset + width, slot]
    else:
        n = int(row[traversal.DEGREE])
        x = 2 * (f * row[traversal.CELLS] - row[traversal.CELL]) - 1
        polynomials = [1.0, x]
        for k in range(1, n):
            polynomials.append(
                ((2 * k + 1) * x * polynomials[-1] - k * polynomials[-2]) / (k + 1)
            )
        base = int(row[traversal.MODES])
        if base >= 0:
            values = path.legendre_coefficients[
                base : base + width, : n + 1
            ] @ np.asarray(polynomials[: n + 1], object)
        else:
            values = [polynomials[j % (n + 1)] for j in range(width)]
    for j in range(width):
        axis = path.components[start + j]
        coefficient = values[j]
        basis[axis, j] = (
            coefficient / length
            if axis < 3 and row[traversal.NORMALIZE]
            else coefficient
        )
    return basis


def eval_relative_motion(
    path: traversal.Traversal, packed: np.ndarray, q: np.ndarray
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
        field = int(row[traversal.FIELD])
        kind = row[traversal.KIND]
        if kind == traversal.FIXED:
            motion = row[traversal.POSE : traversal.MODES].reshape(4, 4)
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
            end = path.coordinates[0, i]
            if row[traversal.METRIC]:
                end = end / length
            lo, hi = row[traversal.LOWER], row[traversal.UPPER]
            span = positive(end - lo) - positive(end - hi)
            h = length * span
            cell = reduced[int(row[traversal.START]) : int(row[traversal.STOP])]
            if not row[traversal.VARIABLE]:
                increments[i] = (
                    packed[field + 1 : field + 7]
                    + eval_strain_basis(path, row, lo, length) @ cell
                ) * h
            else:
                a, b = [
                    packed[field + 1 : field + 7]
                    + eval_strain_basis(path, row, lo + span * f, length, slot) @ cell
                    for slot, f in enumerate((0.21132486540518713, 0.7886751345948129))
                ]
                bracket = np.r_[
                    cross(a[:3], b[:3]), cross(a[:3], b[3:]) + cross(a[3:], b[:3])
                ]
                increments[i] = (a + b) * (0.5 * h) + bracket * ((3**0.5 / 12) * h * h)
            motion = exp_se3(increments[i])
        else:
            xi = np.zeros(6, object)
            start = 3 if kind == traversal.PRISMATIC else 0
            xi[start : start + 3] = (
                packed[field : field + 3] * reduced[int(row[traversal.START])]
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
    path: traversal.Traversal, packed: np.ndarray, q: np.ndarray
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
        poses[i] = poses[int(row[traversal.PARENT])] @ poses[i]
    return [poses[i] for i in path.targets]
