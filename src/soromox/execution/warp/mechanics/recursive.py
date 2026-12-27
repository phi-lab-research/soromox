# ruff: noqa: UP018
"""Matrix free serial inertia products and conjugate gradient solves."""

import warp as wp

from ...mechanics import serial as s
from ...status import OPERATION_IDS, StatusCode
from ..math.spatial import Vec6d, angular_part, linear_part
from .assembly import Dynamics, joint_terms, section_terms
from .kinematics import Path, eval_frame_motion, point_column, spatial_vector

wp.set_module_options({"enable_backward": False})
_FORWARD = wp.constant(OPERATION_IDS["recursive_forward_dynamics"])
_PRODUCT = wp.constant(OPERATION_IDS["inertia_product"])
_INVALID = wp.constant(int(StatusCode.INVALID_INPUT))
_SINGULAR = wp.constant(int(StatusCode.SINGULAR))
_LIMIT = wp.constant(int(StatusCode.NO_CONVERGENCE))


@wp.func
def _range(path: Path, node: int) -> tuple[int, int]:
    """Read the active coordinate range of a relative motion.

    Args:
        path: Parent ordered increments.
        node: Motion index.

    Returns:
        First index and exclusive upper limit.
    """
    start = int(path.steps[node, s.START])
    stop = int(path.steps[node, s.STOP])
    kind = int(path.steps[node, s.KIND])
    if kind == s.FREE:
        stop = 6
    elif kind == s.PLANAR:
        stop = 3
    return start, stop


@wp.func
def _action(
    path: Path, data: Dynamics, w: int, n: int, g: wp.vec3d, bias: bool
) -> None:
    """Propagate accelerations outward and sum world origin wrenches inward.

    Args:
        path: World poses and relative motion columns.
        data: Site inertias and work vectors laid out as passive, armature, residual, direction, product.
        w: Local world row.
        n: Number of velocity coordinates.
        g: Gravitational acceleration.
        bias: Include velocity, gravity and constitutive compensation.

    Returns:
        None. Write the product into the final work vector.
    """
    data.accelerations[w, 0] = Vec6d()
    data.reactions[w, 0] = Vec6d()
    for j in range(n):
        value = data.terms[w, n + j] * data.terms[w, 3 * n + j]
        if bias:
            value += data.terms[w, j]
        data.terms[w, 4 * n + j] = value
    count = path.steps.shape[0]
    for node in range(1, count):
        start, stop = _range(path, node)
        parent = int(path.steps[node, s.PARENT])
        acc = data.accelerations[w, parent]
        for j in range(start, stop):
            acc += path.columns[w, node, j - start] * data.terms[w, 3 * n + j]
        data.accelerations[w, node] = acc
        data.reactions[w, node] = Vec6d()
    for i in range(data.sites.shape[0]):
        node = path.targets[i]
        motion = path.poses[w, node]
        body = data.masses[w, i]
        position = motion.position + motion.rotation * body.com
        tensor = motion.rotation * body.inertia_com * wp.transpose(motion.rotation)
        acc = data.accelerations[w, node]
        spin = wp.vec3d()
        convective = wp.vec3d()
        if bias:
            acc += motion.bias
            spin = angular_part(motion.velocity)
            convective = (
                wp.cross(spin, linear_part(point_column(motion.velocity, position))) - g
            )
        f = (linear_part(point_column(acc, position)) + convective) * body.mass
        moment = (
            tensor * angular_part(acc)
            + wp.cross(spin, tensor * spin)
            + wp.cross(position, f)
        )
        data.reactions[w, node] += spatial_vector(moment, f)
    for k in range(1, count):
        node = count - k
        start, stop = _range(path, node)
        wrench = data.reactions[w, node]
        for j in range(start, stop):
            data.terms[w, 4 * n + j] += wp.dot(path.columns[w, node, j - start], wrench)
        parent = int(path.steps[node, s.PARENT])
        data.reactions[w, parent] += wrench


@wp.kernel
def evaluate_recursive_kernel(
    params: wp.array2d[wp.float64],
    offset: int,
    n: int,
    path: Path,
    data: Dynamics,
    operation: int,
    result: wp.array2d[wp.float64],
    codes: wp.array[int],
) -> None:
    """Apply a serial operator or solve using repeated inertia products.

    Args:
        params: Packed physical fields, state and forcing.
        offset: Start of the velocity aligned configuration slice.
        n: Velocity width.
        path: Kinematic traversal and relative column storage.
        data: Mass descriptors and reusable scratch.
        operation: Requested product, inverse or forward solve.
        result: Output rows.
        codes: Per world failure codes.

    Returns:
        None. Record the effort or acceleration and convergence status.
    """
    w = wp.tid()
    code = int(0)
    zero = wp.float64(0.0)
    valid = eval_frame_motion(path, params, w, offset, n, True, operation != _PRODUCT)
    if not joint_terms(data, params, w, offset, n) or not valid:
        code = _INVALID
    for i in range(params.shape[1]):
        if not wp.isfinite(params[w, i]):
            code = _INVALID
    for i in range(data.sites.shape[0]):
        body = section_terms(data, path, params, w, offset, n, i)
        if body.mass < zero:
            code = _INVALID
        data.masses[w, i] = body
    g = wp.vec3d(params[w, 0], params[w, 1], params[w, 2])
    for j in range(n):
        data.terms[w, 3 * n + j] = wp.where(
            operation == _FORWARD, zero, params[w, offset + 2 * n + j]
        )
    _action(path, data, w, n, g, operation != _PRODUCT)
    if operation != _FORWARD:
        for j in range(n):
            result[w, j] = data.terms[w, 4 * n + j]
    else:
        rr = wp.float64(0.0)
        for j in range(n):
            r = params[w, offset + 2 * n + j] - data.terms[w, 4 * n + j]
            result[w, j] = zero
            data.terms[w, 2 * n + j] = r
            data.terms[w, 3 * n + j] = r
            rr += r * r
        tolerance = rr * wp.float64(1.0e-20)
        for _iteration in range(4 * n + 8):
            if rr <= tolerance or code != 0:
                break
            _action(path, data, w, n, g, False)
            curvature = wp.float64(0.0)
            for j in range(n):
                curvature += data.terms[w, 3 * n + j] * data.terms[w, 4 * n + j]
            if not (curvature > zero):
                code = _SINGULAR
                break
            alpha = rr / curvature
            next_rr = wp.float64(0.0)
            for j in range(n):
                result[w, j] += alpha * data.terms[w, 3 * n + j]
                residual = data.terms[w, 2 * n + j] - alpha * data.terms[w, 4 * n + j]
                data.terms[w, 2 * n + j] = residual
                next_rr += residual * residual
            for j in range(n):
                data.terms[w, 3 * n + j] = (
                    data.terms[w, 2 * n + j] + next_rr / rr * data.terms[w, 3 * n + j]
                )
            rr = next_rr
        if code == 0 and rr > tolerance:
            code = _LIMIT
    for j in range(n):
        if code == 0 and not wp.isfinite(result[w, j]):
            code = _INVALID
    codes[w] = code
    if code != 0:
        for j in range(n):
            result[w, j] = wp.float64(wp.nan)
