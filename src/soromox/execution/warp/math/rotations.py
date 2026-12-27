# ruff: noqa: UP018
"""Native Warp maps for Hamilton quaternions."""

from typing import Any

import warp as wp

from .. import commands as submit


@wp.kernel
def _configuration_kernel(
    q: wp.array2d[Any],
    x: wp.array2d[Any],
    mode: int,
    free: bool,
    scale: wp.float64,
    out: wp.array2d[Any],
) -> None:
    """Map one state per thread.

    Args:
        q: Stored coordinates.
        x: Velocity, displacement or target.
        mode: Rate, retract, difference or normalize.
        free: Whether the first four coordinates are a quaternion.
        scale: Retraction magnitude.
        out: Native result.

    Returns:
        None. Write each mapped row.
    """
    w = wp.tid()
    first = int(0)
    offset = int(0)
    if free:
        base = wp.quatd()
        for i in range(4):
            base[i] = wp.float64(q[w, i])
        if wp.length(base) == wp.float64(0.0):
            for i in range(out.shape[1]):
                out[w, i] = type(q[w, 0])(wp.nan)
            return
        a = wp.normalize(base)
        first = 4
        if mode >= 4:
            factor = wp.float64(0.5)
            if mode == 5 or mode == 7:
                factor = wp.float64(2.0) / wp.dot(base, base)
            vec = wp.vec3d(
                wp.float64(x[w, 0]), wp.float64(x[w, 1]), wp.float64(x[w, 2])
            )
            if mode == 4 or mode == 7:
                lifted = wp.quatd(vec, wp.float64(0.0)) * base
                for i in range(4):
                    out[w, i] = type(q[w, 0])(factor * lifted[i])
                for i in range(4, q.shape[1]):
                    out[w, i] = x[w, i - 1]
            else:
                projected = wp.quatd(vec, wp.float64(x[w, 3])) * wp.quat_inverse(base)
                for i in range(3):
                    out[w, i] = type(q[w, 0])(factor * projected[i])
                for i in range(4, q.shape[1]):
                    out[w, i - 1] = x[w, i]
            return
        if mode == 2:
            b = wp.quatd()
            for i in range(4):
                b[i] = wp.float64(x[w, i])
            d = wp.normalize(b) * wp.quat_inverse(a)
            if d[3] < wp.float64(0.0):
                d = -d
            if wp.length(b) == wp.float64(0.0) or d[3] <= wp.float64(1.0e-7):
                d = wp.quatd(
                    wp.float64(wp.nan),
                    wp.float64(wp.nan),
                    wp.float64(wp.nan),
                    wp.float64(wp.nan),
                )
            u = wp.vec3d(d[0], d[1], d[2])
            size = wp.length(u)
            rot = wp.float64(2.0) * wp.atan2(size, d[3]) * wp.normalize(u)
            for i in range(3):
                out[w, i] = type(q[w, 0])(rot[i])
            offset = -1
        else:
            result = a
            if mode != 3:
                vec = wp.vec3d(
                    wp.float64(x[w, 0]), wp.float64(x[w, 1]), wp.float64(x[w, 2])
                )
                if mode == 0:
                    result = wp.quatd(vec * wp.float64(0.5), wp.float64(0.0)) * base
                else:
                    angle = scale * wp.length(vec)
                    if angle != wp.float64(0.0):
                        result = wp.normalize(
                            wp.quat_from_axis_angle(wp.normalize(vec), angle) * a
                        )
            for i in range(4):
                out[w, i] = type(q[w, 0])(result[i])
    for i in range(first, q.shape[1]):
        j = i
        if free and mode <= 1:
            j = i - 1
        value = x[w, j]
        if mode == 1:
            value = q[w, i] + type(value)(scale) * value
        elif mode == 2:
            value -= q[w, i]
        out[w, i + offset] = value


def transform(
    q: wp.array,
    operand: wp.array,
    mode: str,
    free: bool,
    scale: float = 1.0,
    *,
    out: wp.array | None = None,
) -> wp.array:
    """Launch the requested configuration transformation.

    Args:
        q: World configurations.
        operand: Second array.
        mode: Operation identifier.
        free: Quaternion flag.
        scale: Retraction multiplier.
        out: Optional private stage storage matching the transformed rows.

    Returns:
        Transformed rows.
    """
    width = q.shape[1] - int(
        free and mode in ("difference", "project", "lift_transpose")
    )
    if out is None:
        out = wp.empty((q.shape[0], width), dtype=q.dtype, device=q.device)
    if width:
        submit.launch(
            _configuration_kernel,
            q.shape[0],
            inputs=[
                q,
                operand,
                (
                    "rate",
                    "retract",
                    "difference",
                    "normalize",
                    "lift",
                    "project",
                    "lift_transpose",
                    "project_transpose",
                ).index(mode),
                free,
                wp.float64(scale),
                out,
            ],
            device=q.device,
        )
    return out


def rates(state: Any, *, out: dict | None = None) -> Any:
    """Read per-model configuration rates.

    Args:
        state: Warp plant state.
        out: Optional per-model derivative destinations.

    Returns:
        Native rates or grouped arrays.
    """
    groups = {} if out is None else out
    for model in state.runtime.groups:
        group = state[model]
        if model.spec.root_joint.kind == "free":
            groups[model] = transform(
                group.q, group.v, "rate", True, out=groups.get(model)
            )
        else:
            groups[model] = group.v
    return next(iter(groups.values())) if len(groups) == 1 else groups


def tracing(x: wp.array) -> bool:
    """Check for tracing.

    Args:
        x: Native array.

    Returns:
        False for eager Warp.
    """
    return False


@wp.kernel
def _rotate_kernel(poses: wp.array3d[Any], columns: wp.array3d[Any]) -> None:
    """Rotate one three component column in place.

    Args:
        poses: Frame transforms.
        columns: World Jacobians.

    Returns:
        None. Write local columns.
    """
    i, b, j = wp.tid()
    v = wp.vec3d()
    for k in range(3):
        for r in range(3):
            v[k] += wp.float64(poses[i, r, k]) * wp.float64(columns[i, 3 * b + r, j])
    for k in range(3):
        columns[i, 3 * b + k, j] = type(columns[i, 0, j])(v[k])


def local(poses: wp.array, columns: wp.array) -> wp.array:
    """Rotate both blocks of point velocity into local axes.

    Args:
        poses: Frame transforms.
        columns: World Jacobians.

    Returns:
        Local Jacobians in the provided storage.
    """
    n = poses.size // 16
    d = columns.shape[-1]
    if d:
        wp.launch(
            _rotate_kernel,
            (n, 2, d),
            inputs=[poses.reshape((n, 4, 4)), columns.reshape((n, 6, d))],
            device=poses.device,
        )
    return columns
