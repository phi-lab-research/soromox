"""Differentiate bilateral equations at fixed numerical rank."""

from collections.abc import Callable

import numpy as np

from ...runtime import ModelRuntime
from ..math.expressions import ExpressionGraph, step
from ..math.expressions.lie_algebra import so3
from ..math.expressions.spatial import configuration_rate
from ..mechanics.expressions.kinematics import (
    attachment_pose,
)


def constrained_acceleration(
    runtime: ModelRuntime,
    graph: ExpressionGraph,
    params: dict,
    q: np.ndarray,
    v: np.ndarray,
    free: np.ndarray,
    response: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Eliminate independent bilateral rows in physical order.

    Args:
        runtime: Runtime of the model group.
        graph: Shared scalar expressions.
        params: Symbolic physical inputs.
        q: Configuration.
        v: Tangent velocity.
        free: Unconstrained acceleration.
        response: Apply the inverse inertia to a load.

    Returns:
        Constrained acceleration at constant rank.
    """
    model = runtime.models[0]
    gaps = []
    for closure in model.spec.closures:
        first = attachment_pose(runtime, graph, params, q, closure.first)
        second = attachment_pose(runtime, graph, params, q, closure.second)
        gaps.extend(second[:3, 3] - first[:3, 3])
        if closure.kind == "weld":
            gaps.extend(so3.log(first[:3, :3].T @ second[:3, :3]))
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
    tolerance = 1.0e-11 if runtime.dtype == "float64" else 3.0e-5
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
