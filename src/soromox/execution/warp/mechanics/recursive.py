# ruff: noqa: UP018
"""Matrix free serial inertia products and conjugate gradient solves."""

import warp as wp

from ...mechanics import serial as s
from ...status import OPERATION_IDS, StatusCode
from ..math.spatial import Vec6d, angular_part, linear_part
from .assembly import Dynamics, joint_terms, section_terms
from .kinematics import (
    Path,
    active_columns,
    eval_frame_motion,
    point_column,
    spatial_vector,
)

wp.set_module_options({"enable_backward": False})
_FORWARD = wp.constant(OPERATION_IDS["recursive_forward_dynamics"])
_PRODUCT = wp.constant(OPERATION_IDS["inertia_product"])
_INVALID = wp.constant(int(StatusCode.INVALID_INPUT))
_SINGULAR = wp.constant(int(StatusCode.SINGULAR))
_LIMIT = wp.constant(int(StatusCode.NO_CONVERGENCE))


@wp.func
def _action(
    path: Path, data: Dynamics, world: int, num_dofs: int, gravity: wp.vec3d, bias: bool
) -> None:
    """Propagate accelerations outward and sum world origin wrenches inward.

    Args:
        path: World poses and relative motion columns.
        data: Site inertias and work vectors laid out as passive, armature, residual, direction, product.
        world: Local world row.
        num_dofs: Number of velocity coordinates.
        gravity: Gravitational acceleration.
        bias: Include velocity, gravity and constitutive compensation.

    Returns:
        None. Write the product into the final work vector.
    """
    data.accelerations[world, 0] = Vec6d()
    data.reactions[world, 0] = Vec6d()
    for j in range(num_dofs):
        value = data.terms[world, num_dofs + j] * data.terms[world, 3 * num_dofs + j]
        if bias:
            value += data.terms[world, j]
        data.terms[world, 4 * num_dofs + j] = value
    count = path.steps.shape[0]
    for node in range(1, count):
        start, stop = active_columns(path, node)
        parent = int(path.steps[node, s.PARENT])
        acc = data.accelerations[world, parent]
        for j in range(start, stop):
            acc += (
                path.columns[world, node, j - start]
                * data.terms[world, 3 * num_dofs + j]
            )
        data.accelerations[world, node] = acc
        data.reactions[world, node] = Vec6d()
    for i in range(data.sites.shape[0]):
        node = path.targets[i]
        motion = path.poses[world, node]
        body = data.masses[world, i]
        position = motion.position + motion.rotation * body.com
        tensor = motion.rotation * body.inertia_com * wp.transpose(motion.rotation)
        acc = data.accelerations[world, node]
        spin = wp.vec3d()
        convective = wp.vec3d()
        if bias:
            acc += motion.bias
            spin = angular_part(motion.velocity)
            convective = (
                wp.cross(spin, linear_part(point_column(motion.velocity, position)))
                - gravity
            )
        f = (linear_part(point_column(acc, position)) + convective) * body.mass
        moment = (
            tensor * angular_part(acc)
            + wp.cross(spin, tensor * spin)
            + wp.cross(position, f)
        )
        data.reactions[world, node] += spatial_vector(moment, f)
    for k in range(1, count):
        node = count - k
        start, stop = active_columns(path, node)
        wrench = data.reactions[world, node]
        for j in range(start, stop):
            data.terms[world, 4 * num_dofs + j] += wp.dot(
                path.columns[world, node, j - start], wrench
            )
        parent = int(path.steps[node, s.PARENT])
        data.reactions[world, parent] += wrench


@wp.kernel
def evaluate_recursive_kernel(
    params: wp.array2d[wp.float64],
    offset: int,
    num_dofs: int,
    path: Path,
    data: Dynamics,
    operation_id: int,
    result: wp.array2d[wp.float64],
    status_codes: wp.array[int],
) -> None:
    """Apply a serial operator or solve using repeated inertia products.

    Launch one thread per world. Each thread owns the motion, reaction and
    solver scratch for its row until the result and status have been written.

    Args:
        params: Packed physical fields, state and forcing.
        offset: Start of the velocity aligned configuration slice.
        num_dofs: Velocity width.
        path: Kinematic traversal and relative column storage.
        data: Mass descriptors and reusable scratch.
        operation_id: Requested product, inverse or forward solve.
        result: Output rows.
        status_codes: Per world failure codes.

    Returns:
        None. Record the effort or acceleration and convergence status.
    """
    world = wp.tid()
    code = int(0)
    zero = wp.float64(0.0)
    valid = eval_frame_motion(
        path, params, world, offset, num_dofs, True, operation_id != _PRODUCT
    )
    if not joint_terms(data, params, world, offset, num_dofs) or not valid:
        code = _INVALID
    for i in range(params.shape[1]):
        if not wp.isfinite(params[world, i]):
            code = _INVALID
    for i in range(data.sites.shape[0]):
        body = section_terms(data, path, params, world, offset, num_dofs, i)
        if body.mass < zero:
            code = _INVALID
        data.masses[world, i] = body
    gravity = wp.vec3d(params[world, 0], params[world, 1], params[world, 2])
    for j in range(num_dofs):
        data.terms[world, 3 * num_dofs + j] = wp.where(
            operation_id == _FORWARD, zero, params[world, offset + 2 * num_dofs + j]
        )
    _action(path, data, world, num_dofs, gravity, operation_id != _PRODUCT)
    if operation_id != _FORWARD:
        for j in range(num_dofs):
            result[world, j] = data.terms[world, 4 * num_dofs + j]
    else:
        rr = wp.float64(0.0)
        for j in range(num_dofs):
            r = (
                params[world, offset + 2 * num_dofs + j]
                - data.terms[world, 4 * num_dofs + j]
            )
            result[world, j] = zero
            data.terms[world, 2 * num_dofs + j] = r
            data.terms[world, 3 * num_dofs + j] = r
            rr += r * r
        tolerance = rr * wp.float64(1.0e-20)
        for _iteration in range(4 * num_dofs + 8):
            if rr <= tolerance or code != 0:
                break
            _action(path, data, world, num_dofs, gravity, False)
            curvature = wp.float64(0.0)
            for j in range(num_dofs):
                curvature += (
                    data.terms[world, 3 * num_dofs + j]
                    * data.terms[world, 4 * num_dofs + j]
                )
            if not (curvature > zero):
                code = _SINGULAR
                break
            alpha = rr / curvature
            next_rr = wp.float64(0.0)
            for j in range(num_dofs):
                result[world, j] += alpha * data.terms[world, 3 * num_dofs + j]
                residual = (
                    data.terms[world, 2 * num_dofs + j]
                    - alpha * data.terms[world, 4 * num_dofs + j]
                )
                data.terms[world, 2 * num_dofs + j] = residual
                next_rr += residual * residual
            for j in range(num_dofs):
                data.terms[world, 3 * num_dofs + j] = (
                    data.terms[world, 2 * num_dofs + j]
                    + next_rr / rr * data.terms[world, 3 * num_dofs + j]
                )
            rr = next_rr
        if code == 0 and rr > tolerance:
            code = _LIMIT
    for j in range(num_dofs):
        if code == 0 and not wp.isfinite(result[world, j]):
            code = _INVALID
    status_codes[world] = code
    if code != 0:
        for j in range(num_dofs):
            result[world, j] = wp.float64(wp.nan)
