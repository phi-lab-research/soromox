"""Differentiate bilateral equations at fixed numerical rank."""

from collections.abc import Callable

import numpy as np

from ....model import Frame
from ...mechanics import traversal
from ...runtime import ModelRuntime
from ..math.expressions import ExpressionGraph, sqrt, step
from ..math.expressions.spatial import configuration_rate
from ..mechanics.expressions.kinematics import eval_frame_poses, pack_traversal


def attachment_pose(
    run: ModelRuntime, graph: ExpressionGraph, params: dict, q: np.ndarray, frame: Frame
) -> np.ndarray:
    """Record a frame pose on the same graph as the free acceleration.

    Args:
        run: Runtime of the model group.
        graph: Scalar expression recording.
        params: Symbolic parameter fields.
        q: Configuration.
        frame: Selected attachment.

    Returns:
        World transform of the attachment.
    """
    model = run.models[0]
    path = traversal.kinematics(
        model, run.num_worlds, frame, run._frame_rows.get(model)
    )
    packed = pack_traversal(graph, path, params)
    return eval_frame_poses(path, packed, q)[0]


def _rotation_error(rotation: np.ndarray) -> np.ndarray:
    """Record the rotation logarithm away from the half turn singularity.

    Args:
        rotation: Relative rotation of the attachments.

    Returns:
        Rotation vector in first frame axes.
    """
    vector = (
        np.array(
            [
                rotation[2, 1] - rotation[1, 2],
                rotation[0, 2] - rotation[2, 0],
                rotation[1, 0] - rotation[0, 1],
            ],
            object,
        )
        * 0.5
    )
    # Halve five times so the sine is below 0.1. The asin series then
    # converges at machine precision without a square root at identity.
    cosine = (rotation.trace() - 1) * 0.5
    for _ in range(5):
        cosine = sqrt(0.5 * (1 + cosine))
        vector = vector * (0.5 / cosine)
    squared = vector @ vector
    coefficient = 1.0
    factor = 1.0
    for i in range(1, 10):
        coefficient *= (2 * i - 1) ** 2 / (2 * i * (2 * i + 1))
        factor += coefficient * squared**i
    return vector * (32 * factor)


def constrained_acceleration(
    run: ModelRuntime,
    graph: ExpressionGraph,
    params: dict,
    q: np.ndarray,
    v: np.ndarray,
    free: np.ndarray,
    response: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Eliminate independent bilateral rows in physical order.

    Args:
        run: Runtime of the model group.
        graph: Shared scalar expressions.
        params: Symbolic physical inputs.
        q: Configuration.
        v: Tangent velocity.
        free: Unconstrained acceleration.
        response: Apply the inverse inertia to a load.

    Returns:
        Constrained acceleration at constant rank.
    """
    model = run.models[0]
    gaps = []
    for closure in model.spec.closures:
        first = attachment_pose(run, graph, params, q, closure.first)
        second = attachment_pose(run, graph, params, q, closure.second)
        gaps.extend(second[:3, 3] - first[:3, 3])
        if closure.kind == "weld":
            gaps.extend(_rotation_error(first[:3, :3].T @ second[:3, :3]))
    for entry in model.spec.constraints:
        gaps.append(q[model[entry.coordinate].q.start] - entry.target)
    position = np.array(gaps, object)
    jac = np.stack(
        [
            graph.jvp(q, position, tangent=configuration_rate(q, unit))
            for unit in np.eye(len(v))
        ],
        axis=1,
    )
    bias = graph.jvp(q, jac, tangent=configuration_rate(q, v)) @ v
    columns = np.stack([response(row) for row in jac], axis=1)
    system = jac @ columns
    tolerance = 1.0e-11 if run.dtype == "float64" else 3.0e-5
    threshold = system.diagonal().copy() * tolerance
    rhs = -(jac @ free + bias)
    # Match the primal elimination. A dependent row has a zero multiplier
    # and a safe denominator, including when the original diagonal is zero.
    for i in range(len(rhs)):
        pivot = system[i, i]
        active = step(pivot - threshold[i])
        inverse = active / (pivot * active + (1 - active))
        system[i, i:] = system[i, i:] * inverse
        rhs[i] = rhs[i] * inverse
        for j in range(i + 1, len(rhs)):
            factor = system[j, i]
            system[j, i:] -= system[i, i:] * factor
            rhs[j] -= factor * rhs[i]
    for i in reversed(range(len(rhs))):
        rhs[i] -= system[i, i + 1 :] @ rhs[i + 1 :] if i + 1 < len(rhs) else 0.0
    return free + columns @ rhs
