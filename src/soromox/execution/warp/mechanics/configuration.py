# ruff: noqa: UP018, SIM109
# Warp kernels need explicit scalar conversions and comparisons.
"""Generalized coordinate rates, displacements and tangent maps in Warp."""

from typing import Any

import warp as wp

from ...arrays import State
from ..scheduling import commands as submit

_RATE = 0
_RETRACT = 1
_DIFFERENCE = 2
_NORMALIZE = 3
_LIFT = 4
_PROJECT = 5
_LIFT_TRANSPOSE = 6
_PROJECT_TRANSPOSE = 7
_OPERATION_IDS = {
    "rate": _RATE,
    "retract": _RETRACT,
    "difference": _DIFFERENCE,
    "normalize": _NORMALIZE,
    "lift": _LIFT,
    "project": _PROJECT,
    "lift_transpose": _LIFT_TRANSPOSE,
    "project_transpose": _PROJECT_TRANSPOSE,
}


@wp.func
def apply_configuration_row(
    w: int,
    q: wp.array2d[Any],
    operand: wp.array2d[Any],
    operation_id: int,
    has_free_root: bool,
    scale: wp.float64,
    out: wp.array2d[Any],
) -> None:
    """Compute one configuration operation per world and thread.

    Args:
        w: Local world row.
        q: Stored coordinates.
        operand: Velocity, displacement or target.
        operation_id: Operation index for a coordinate change or tangent transformation.
        has_free_root: Whether the first four coordinates are a quaternion.
        scale: Retraction magnitude.
        out: Native result.

    Returns:
        None. Write each mapped row.
    """

    first_coordinate = int(0)
    output_offset = int(0)
    if has_free_root:
        base = wp.quatd()
        for i in range(4):
            base[i] = wp.float64(q[w, i])
        if wp.length(base) == wp.float64(0.0):
            for i in range(out.shape[1]):
                out[w, i] = type(q[w, 0])(wp.nan)
            return
        orientation = wp.normalize(base)
        first_coordinate = 4
        if operation_id >= _LIFT:
            factor = wp.float64(0.5)
            if operation_id == _PROJECT or operation_id == _PROJECT_TRANSPOSE:
                factor = wp.float64(2.0) / wp.dot(base, base)
            vec = wp.vec3d(
                wp.float64(operand[w, 0]),
                wp.float64(operand[w, 1]),
                wp.float64(operand[w, 2]),
            )
            if operation_id == _LIFT or operation_id == _PROJECT_TRANSPOSE:
                lifted = wp.quatd(vec, wp.float64(0.0)) * base
                for i in range(4):
                    out[w, i] = type(q[w, 0])(factor * lifted[i])
                for i in range(4, q.shape[1]):
                    out[w, i] = operand[w, i - 1]
            else:
                projected = wp.quatd(vec, wp.float64(operand[w, 3])) * wp.quat_inverse(
                    base
                )
                for i in range(3):
                    out[w, i] = type(q[w, 0])(factor * projected[i])
                for i in range(4, q.shape[1]):
                    out[w, i - 1] = operand[w, i]
            return
        if operation_id == _DIFFERENCE:
            target = wp.quatd()
            for i in range(4):
                target[i] = wp.float64(operand[w, i])
            relative = wp.normalize(target) * wp.quat_inverse(orientation)
            if relative[3] < wp.float64(0.0):
                relative = -relative
            if wp.length(target) == wp.float64(0.0) or relative[3] <= wp.float64(
                1.0e-7
            ):
                relative = wp.quatd(
                    wp.float64(wp.nan),
                    wp.float64(wp.nan),
                    wp.float64(wp.nan),
                    wp.float64(wp.nan),
                )
            vector = wp.vec3d(relative[0], relative[1], relative[2])
            magnitude = wp.length(vector)
            rotation_vector = (
                wp.float64(2.0)
                * wp.atan2(magnitude, relative[3])
                * wp.normalize(vector)
            )
            for i in range(3):
                out[w, i] = type(q[w, 0])(rotation_vector[i])
            output_offset = -1
        else:
            result = orientation
            if operation_id != _NORMALIZE:
                vec = wp.vec3d(
                    wp.float64(operand[w, 0]),
                    wp.float64(operand[w, 1]),
                    wp.float64(operand[w, 2]),
                )
                if operation_id == _RATE:
                    result = wp.quatd(vec * wp.float64(0.5), wp.float64(0.0)) * base
                else:
                    angle = scale * wp.length(vec)
                    if angle != wp.float64(0.0):
                        result = wp.normalize(
                            wp.quat_from_axis_angle(wp.normalize(vec), angle)
                            * orientation
                        )
            for i in range(4):
                out[w, i] = type(q[w, 0])(result[i])
    for i in range(first_coordinate, q.shape[1]):
        j = i
        if has_free_root and (operation_id == _RATE or operation_id == _RETRACT):
            j = i - 1
        value = operand[w, j]
        if operation_id == _RETRACT:
            value = q[w, i] + type(value)(scale) * value
        elif operation_id == _DIFFERENCE:
            value -= q[w, i]
        out[w, i + output_offset] = value


@wp.kernel
def _apply_configuration_operation_kernel(
    q: wp.array2d[Any],
    operand: wp.array2d[Any],
    operation_id: int,
    has_free_root: bool,
    scale: wp.float64,
    out: wp.array2d[Any],
) -> None:
    """Compute one configuration operation per world and thread.

    Args:
        q: Stored coordinates.
        operand: Velocity, displacement or target.
        operation_id: Operation index for a coordinate change or tangent transformation.
        has_free_root: Whether the first four coordinates are a quaternion.
        scale: Retraction magnitude.
        out: Native result.

    Returns:
        None. Write each mapped row.
    """
    w = wp.tid()
    apply_configuration_row(w, q, operand, operation_id, has_free_root, scale, out)


def apply_configuration_operation(
    q: wp.array,
    operand: wp.array,
    operation: str,
    *,
    has_free_root: bool,
    scale: float = 1.0,
    out: wp.array | None = None,
) -> wp.array:
    """Launch the requested configuration transformation.

    Args:
        q: World configurations.
        operand: Velocity, displacement, target configuration or tangent rows.
        operation: Operation identifier.
        has_free_root: Whether the root stores a quaternion.
        scale: Retraction multiplier.
        out: Optional private stage storage matching the transformed rows.

    Returns:
        One row per world in stored coordinates for rate, retraction, normalization,
        lift and transposed projection, or in velocity order otherwise.

    Raises:
        ValueError: If the configuration operation is unknown.
    """
    try:
        operation_id = _OPERATION_IDS[operation]
    except KeyError:
        raise ValueError(f"Unknown configuration operation {operation}") from None
    width = q.shape[1] - int(
        has_free_root and operation in ("difference", "project", "lift_transpose")
    )
    if out is None:
        out = wp.empty((q.shape[0], width), dtype=q.dtype, device=q.device)
    if width:
        submit.launch(
            _apply_configuration_operation_kernel,
            q.shape[0],
            inputs=[
                q,
                operand,
                operation_id,
                has_free_root,
                wp.float64(scale),
                out,
            ],
            device=q.device,
        )
    return out


def configuration_rates(state: State, *, out: dict | None = None) -> wp.array | dict:
    """Read per-model configuration rates.

    Args:
        state: Warp plant state.
        out: Optional per-model derivative destinations.

    Returns:
        Stored coordinate derivatives with nq columns, grouped by model when
        the runtime contains different models.
    """
    if (
        len(state.runtime.groups) == 1
        and state.runtime.models[0].spec.root_joint.kind != "free"
    ):
        return state.v
    groups = {} if out is None else out
    for model in state.runtime.groups:
        group = state[model]
        if model.spec.root_joint.kind == "free":
            groups[model] = apply_configuration_operation(
                group.q, group.v, "rate", has_free_root=True, out=groups.get(model)
            )
        else:
            groups[model] = group.v
    return next(iter(groups.values())) if len(groups) == 1 else groups
