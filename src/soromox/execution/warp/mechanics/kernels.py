# ruff: noqa: UP018
"""Small fixed base systems using the shared double precision Warp SE(3) operators."""

from typing import Any

import warp as wp

from ...mechanics import OPERATIONS, layout
from ...status import StatusCode
from ..math.spatial import Vec6d
from .assembly import (
    RodSection,
    Terms,
    accumulate_point,
    joint_terms,
    rod_section,
    site_inertia,
)
from .dynamics import eval_forward_dynamics, eval_inverse_dynamics
from .kinematics import frame_jacobian, frame_motion

wp.set_module_options({"enable_backward": False})
_FORWARD_KINEMATICS = wp.constant(OPERATIONS.index("forward_kinematics") + 1)
_JACOBIAN = wp.constant(OPERATIONS.index("jacobian") + 1)
_INERTIA_MATRIX = wp.constant(OPERATIONS.index("inertia_matrix") + 1)
_CORIOLIS_FORCE = wp.constant(OPERATIONS.index("coriolis_force") + 1)
_GRAVITY_FORCE = wp.constant(OPERATIONS.index("gravity_force") + 1)
_PASSIVE_FORCE = wp.constant(OPERATIONS.index("passive_force") + 1)
_FORWARD_DYNAMICS = wp.constant(OPERATIONS.index("forward_dynamics") + 1)
_INVERSE_DYNAMICS = wp.constant(OPERATIONS.index("inverse_dynamics") + 1)
_DYNAMICS_TERMS = wp.constant(OPERATIONS.index("dynamics_terms") + 1)
_INVALID_INPUT = wp.constant(int(StatusCode.INVALID_INPUT))
_SINGULAR = wp.constant(int(StatusCode.SINGULAR))


@wp.kernel
def pack(
    source: wp.array[Any],
    width: int,
    start: int,
    shared: bool,
    rows: wp.array[int],
    use_global: bool,
    target: wp.array2d[wp.float64],
) -> None:
    """Copy a physical field into the workspace, broadcasting singleton rows.

    Args:
        source: Contiguous flattened input.
        width: Scalars per source row.
        start: First destination column.
        shared: Use source row zero for every world.
        rows: Global world IDs of this group.
        use_global: Gather the source by global ID instead of local row.
        target: Packed double precision inputs for this group.

    Returns:
        None. Write the selected field into the target row.
    """
    i, j = wp.tid()
    r = i
    if use_global:
        r = rows[i]
    if shared:
        r = 0
    target[i, start + j] = wp.float64(source[r * width + j])


@wp.kernel
def evaluate(
    p: wp.array2d[wp.float64],
    offset: int,
    n: int,
    active: wp.array[int],
    tip: wp.vec3d,
    stations: wp.array3d[wp.float64],
    coupled: wp.array2d[wp.float64],
    op: int,
    result: wp.array2d[wp.float64],
    codes: wp.array[int],
) -> None:
    """Assemble one independent system per thread using resolved physical sites.

    Args:
        p: Packed rows from mechanics.fields, followed by q, v and load or acceleration.
        offset: Index of the first configuration column.
        n: Active velocity dimension, at most six.
        active: Strain component indices, empty for the rigid arm.
        tip: Elbow position in the upper link frame.
        stations: Frame depth, coordinate, fraction flag, translation, rotation,
            body data offset and quadrature weight for every sample.
        coupled: Joint preload, stiffness and damping matrices in row order.
        op: Mechanical operation ID shared by both backends.
        result: Flattened output for each world in this group.
        codes: Group failure codes for the current operation.

    Returns:
        None. Thread i writes row i of result and codes. The combined row
        contains the flattened inertia matrix, then Cv, G and P in order.

    """
    i = wp.tid()
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    rod = active.shape[0] > 0
    dynamics = op != _FORWARD_KINEMATICS and op != _JACOBIAN
    return_terms = op == _DYNAMICS_TERMS
    inverse = op == _INVERSE_DYNAMICS
    combined = return_terms or inverse or op == _FORWARD_DYNAMICS
    need_inertia = combined or op == _INERTIA_MATRIX
    need_coriolis = combined or op == _CORIOLIS_FORCE
    need_gravity = combined or op == _GRAVITY_FORCE
    need_passive = combined or op == _PASSIVE_FORCE
    failed = int(0)
    q = Vec6d()
    v = Vec6d()
    operand = Vec6d()
    xi = Vec6d()
    speed = Vec6d()
    terms = Terms()
    section = RodSection()
    g = wp.vec3d(p[i, 0], p[i, 1], p[i, 2])
    for j in range(n):
        q[j] = p[i, offset + j]
        v[j] = p[i, offset + n + j]
        operand[j] = p[i, offset + 2 * n + j]
        if not wp.isfinite(q[j]):
            failed = _INVALID_INPUT
    if dynamics:
        for j in range(p.shape[1]):
            if not wp.isfinite(p[i, j]):
                failed = _INVALID_INPUT
    if rod:
        L = p[i, layout.LENGTH]
        if zero >= L:
            failed = _INVALID_INPUT
        for k in range(6):
            xi[k] = p[i, layout.REFERENCE_STRAIN + k]
        delta = Vec6d()
        for j in range(n):
            k = active[j]
            xi[k] += q[j]
            speed[k] = v[j]
            delta[k] = q[j]
        if dynamics:
            section = rod_section(p, i, active, delta, need_passive)
            terms.passive_force = section.passive
            if section.code != 0:
                failed = section.code
    elif dynamics:
        terms, code = joint_terms(p, i, q, v, coupled, need_passive)
        if code != 0:
            failed = code
    for st in range(stations.shape[1]):
        s = stations[i, st, 1]
        if rod and stations[i, st, 2] > zero:
            s *= p[i, layout.LENGTH]
        if rod and (s < zero or s > p[i, layout.LENGTH]):
            failed = _INVALID_INPUT
        if op == _PASSIVE_FORCE:
            continue
        m = frame_motion(p, i, q, v, xi, speed, active, tip, stations, st, s)
        rot = m.R
        pos = m.origin
        mass = wp.float64(0.0)
        tensor = wp.mat33d()
        if dynamics:
            mass, tensor, pos = site_inertia(
                p, i, int(stations[i, st, 15]), stations[i, st, 16], section, rot, pos
            )
            if mass < zero:
                failed = _INVALID_INPUT
        if op == _FORWARD_KINEMATICS:
            for a in range(4):
                for b in range(4):
                    val = wp.float64(0.0)
                    if a < 3 and b < 3:
                        val = rot[a, b]
                    elif a < 3:
                        val = pos[a]
                    elif b == 3:
                        val = one
                    result[i, 16 * st + 4 * a + b] = val
        else:
            J = frame_jacobian(m.columns, pos, n)
            if op == _JACOBIAN:
                for j in range(n):
                    for k in range(6):
                        result[i, (6 * st + k) * n + j] = J[k, j]
            else:
                terms = accumulate_point(
                    terms,
                    n,
                    J,
                    m.rate,
                    pos,
                    rot,
                    mass,
                    tensor,
                    v,
                    g,
                    need_inertia,
                    need_coriolis,
                    need_gravity,
                )
    if op == _INERTIA_MATRIX or return_terms:
        for a in range(n):
            for b in range(n):
                result[i, n * a + b] = terms.inertia_matrix[a, b]
            if return_terms:
                result[i, n * n + a] = terms.coriolis_force[a]
                result[i, n * n + n + a] = terms.gravity_force[a]
                result[i, n * n + 2 * n + a] = terms.passive_force[a]
    elif dynamics:
        load = terms.coriolis_force
        if op == _GRAVITY_FORCE:
            load = terms.gravity_force
        elif op == _PASSIVE_FORCE:
            load = terms.passive_force
        elif inverse:
            load = eval_inverse_dynamics(terms, operand)
        elif op == _FORWARD_DYNAMICS:
            load = eval_forward_dynamics(terms, operand, n)
            if failed == 0 and not wp.isfinite(load[0]):
                failed = _SINGULAR
        for j in range(n):
            result[i, j] = load[j]
    for j in range(result.shape[1]):
        if failed == 0 and not wp.isfinite(result[i, j]):
            failed = _INVALID_INPUT
    codes[i] = failed
    if failed != 0:
        for j in range(result.shape[1]):
            result[i, j] = wp.float64(wp.nan)


@wp.kernel
def scatter_codes(
    rows: wp.array[int], codes: wp.array[int], output: wp.array[int]
) -> None:
    """Restore caller world order after a model batch.

    Args:
        rows: Global IDs in group order.
        codes: One diagnostic code per group row.
        output: Destination in caller world order.

    Returns:
        None. Write codes to their global world indices.
    """
    i = wp.tid()
    output[rows[i]] = codes[i]


@wp.kernel
def narrow(source: wp.array2d[wp.float64], target: wp.array2d[wp.float32]) -> None:
    """Write a result in the requested single precision storage.

    Args:
        source: Double precision results in group order.
        target: Single precision destination with matching shape.

    Returns:
        None. Store each value in the target precision.
    """
    i, j = wp.tid()
    target[i, j] = wp.float32(source[i, j])
