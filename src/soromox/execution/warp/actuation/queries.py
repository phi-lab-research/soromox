# ruff: noqa: UP018
"""Project prescribed tendon and geared joint efforts in native Warp arrays."""

from dataclasses import replace
from typing import Any

import warp as wp

from .... import model as sm
from ...actuation.layout import span_layout
from ..operands import gather


@wp.kernel
def _span_kernel(
    nodes: wp.array2d[wp.float64],
    basis: wp.array3d[wp.float64],
    length: wp.array[Any],
    reference: wp.array2d[Any],
    q: wp.array2d[Any],
    first_q: int,
    first_v: int,
    channel: int,
    coordinate: wp.array2d[Any],
    matrix: wp.array3d[Any],
):
    """Integrate negative length and project each strain variation by virtual work.

    Args:
        nodes: Weights, reference distances, offsets, slopes and directions.
        basis: Local strain modes at the quadrature nodes.
        length: Link lengths in meters.
        reference: Intrinsic strain.
        q: Configuration rows.
        first_q: First configuration coefficient.
        first_v: First strain velocity.
        channel: Effort column.
        coordinate: Accumulated shortening.
        matrix: Signed projection columns.
    """
    w = wp.tid()
    link_length = wp.float64(length[w % length.shape[0]])
    row = w % reference.shape[0]
    for i in range(nodes.shape[0]):
        slope = wp.vec3d(wp.float64(0.0), nodes[i, 4], nodes[i, 5])
        r = (
            wp.vec3d(wp.float64(0.0), nodes[i, 2], nodes[i, 3])
            + link_length * nodes[i, 1] * slope
        )
        k = wp.vec3d()
        sigma = wp.vec3d()
        for j in range(3):
            k[j] = wp.float64(reference[row, j])
            sigma[j] = wp.float64(reference[row, j + 3])
            for c in range(basis.shape[1]):
                k[j] += basis[i, c, j] * wp.float64(q[w, first_q + c])
                sigma[j] += basis[i, c, j + 3] * wp.float64(q[w, first_q + c])
        tangent = nodes[i, 6] * (sigma + wp.cross(k, r)) + slope
        size = wp.length(tangent)
        weight = -link_length * nodes[i, 0]
        if link_length <= wp.float64(0.0) or size <= wp.float64(0.0):
            weight = wp.float64(wp.nan)
        coordinate[w, channel] += type(reference[row, 0])(weight * size)
        force = weight * nodes[i, 6] * wp.normalize(tangent)
        moment = wp.cross(r, force)
        for c in range(basis.shape[1]):
            value = wp.float64(0.0)
            for j in range(3):
                value += moment[j] * basis[i, c, j] + force[j] * basis[i, c, j + 3]
            matrix[w, first_v + c, channel] += type(reference[row, 0])(value)


@wp.kernel
def _joint_kernel(
    gear: wp.array[Any],
    q: wp.array2d[Any],
    qi: int,
    vi: int,
    channel: int,
    coordinate: wp.array2d[Any],
    matrix: wp.array3d[Any],
):
    """Write geared coordinate and signed force column.

    Args:
        gear: Per-world signed ratio.
        q: Configuration.
        qi: Position index.
        vi: Velocity index.
        channel: Effort index.
        coordinate: Geared position.
        matrix: Output effort projection.
    """
    w = wp.tid()
    ratio = gear[w % gear.shape[0]]
    if ratio == type(ratio)(0.0):
        ratio = type(ratio)(wp.nan)
    coordinate[w, channel] = ratio * q[w, qi]
    matrix[w, vi, channel] = ratio


@wp.kernel
def _effort_kernel(
    u: wp.array2d[Any],
    z: wp.array2d[Any],
    tau: wp.array[Any],
    memory: int,
    limits: wp.vec4d,
    channel: int,
    effort: wp.array2d[Any],
    rates: wp.array2d[Any],
):
    """Apply command bounds, filter and effort bounds in that order.

    Args:
        u: One command column.
        z: Actuator memory.
        tau: Filter time constants.
        memory: Filter index or minus one.
        limits: Command and effort intervals.
        channel: Output index.
        effort: Limited efforts.
        rates: Continuous state derivative.
    """
    w = wp.tid()
    raw = wp.float64(u[w % u.shape[0], 0])
    x = wp.clamp(raw, limits[0], limits[1])
    if memory >= 0:
        t = wp.float64(tau[w % tau.shape[0]])
        old = wp.float64(z[w, memory])
        if t <= wp.float64(0.0) or not wp.isfinite(t) or not wp.isfinite(raw):
            x = wp.float64(wp.nan)
        rates[w, memory] = type(u[0, 0])((x - old) / t)
        x = old
    effort[w, channel] = type(u[0, 0])(wp.clamp(x, limits[2], limits[3]))
    if not wp.isfinite(raw) or not wp.isfinite(x):
        effort[w, channel] = type(u[0, 0])(wp.nan)


@wp.kernel
def _project_kernel(
    matrix: wp.array3d[Any],
    coords: wp.array2d[Any],
    v: wp.array2d[Any],
    effort: wp.array2d[Any],
    external: wp.array2d[Any],
    rates: wp.array2d[Any],
    ids: wp.array[int],
    force: wp.array2d[Any],
    speed: wp.array2d[Any],
    codes: wp.array[int],
):
    """Compute power conjugate rates and forces in each world.

    Args:
        matrix: Effort projection.
        coords: Signed transmission coordinates.
        v: Generalized velocity.
        effort: Limited effort channels.
        external: Additional generalized force.
        rates: Filter derivatives.
        ids: Global world order.
        force: Total load.
        speed: Transmission rates.
        codes: Global status buffer.
    """
    w = wp.tid()
    valid = bool(True)
    for j in range(v.shape[1]):
        value = external[w % external.shape[0], j]
        for c in range(matrix.shape[2]):
            value += matrix[w, j, c] * effort[w, c]
            speed[w, c] += matrix[w, j, c] * v[w, j]
        force[w, j] = value
        valid = valid and wp.isfinite(value)
    for c in range(matrix.shape[2]):
        valid = (
            valid
            and wp.isfinite(coords[w, c])
            and wp.isfinite(speed[w, c])
            and wp.isfinite(effort[w, c])
        )
    for j in range(rates.shape[1]):
        valid = valid and wp.isfinite(rates[w, j])
    if not valid:
        codes[ids[w]] = 1
        for j in range(v.shape[1]):
            force[w, j] = type(v[w, j])(wp.nan)


def resolve(runtime):
    """Upload each route once for a Warp model group.

    Args:
        runtime: Selected Warp runtime.

    Returns:
        Evaluator with static route buffers and editable physical inputs.
    """
    device = runtime.device
    dtype = getattr(wp, runtime.dtype)
    plans = {}
    indices = {}
    for model, ids in runtime.groups.items():
        indices[model] = wp.array(ids, dtype=int, device=device)
        for d in model.spec.actuators:
            if isinstance(d.transmission, sm.Tendon):
                plans[model, d] = []
                for span in d.transmission.route.elements:
                    p = span_layout(model, span)
                    plans[model, d].append(
                        replace(
                            p,
                            nodes=wp.array(p.nodes, dtype=wp.float64, device=device),
                            basis=wp.array(p.basis, dtype=wp.float64, device=device),
                        )
                    )

    def evaluate(params, state, control, external, geometry):
        groups = {}
        status = runtime.status()
        codes = wp.zeros(runtime.num_worlds, dtype=int, device=device)
        for model, ids in runtime.groups.items():
            n, nv, ne = len(ids), model.num_generalized_velocities, model.num_efforts
            q, v, z = state[model].q, state[model].v, state[model].actuator_state
            matrix = wp.zeros((n, nv, ne), dtype=dtype, device=device)
            coords = wp.zeros((n, ne), dtype=dtype, device=device)
            speed, effort = wp.zeros_like(coords), wp.zeros_like(coords)
            rates, force = wp.zeros_like(z), wp.zeros_like(v)
            for c, d in enumerate(model.spec.actuators):
                target = d.transmission
                tendon = isinstance(target, sm.Tendon)
                if tendon:
                    for plan in plans[model, d]:
                        link = params[model][plan.link]
                        wp.launch(
                            _span_kernel,
                            n,
                            inputs=[
                                plan.nodes,
                                plan.basis,
                                link.length,
                                link.reference_strain,
                                q,
                                plan.q.start,
                                plan.v.start,
                                c,
                                coords,
                                matrix,
                            ],
                            device=device,
                        )
                else:
                    joint = model[target.joint].layout
                    wp.launch(
                        _joint_kernel,
                        n,
                        inputs=[
                            params[model][d].gear,
                            q,
                            joint.q.start,
                            joint.v.start,
                            c,
                            coords,
                            matrix,
                        ],
                        device=device,
                    )
                if geometry:
                    continue
                u = (
                    control[model][d].u
                    if control is not None
                    else wp.zeros((1, 1), dtype=dtype, device=device)
                )
                memory = model[d].actuator_state.start if d.command_filter else -1
                tau = params[model][d].time_constant if memory >= 0 else u.flatten()
                bounds = (0.0 if tendon else -float("inf"), float("inf"))
                limits = wp.vec4d(
                    *(d.command_ranges or (bounds,))[0],
                    *(d.effort_ranges or (bounds,))[0],
                )
                wp.launch(
                    _effort_kernel,
                    n,
                    inputs=[u, z, tau, memory, limits, c, effort, rates],
                    device=device,
                )
            load = external
            if load is None:
                load = wp.zeros((1, nv), dtype=dtype, device=device)
            elif isinstance(load, dict):
                load = load[model]
            elif len(runtime.groups) > 1 and load.shape[0] != 1:
                load = gather(load, ids, None)
            wp.launch(
                _project_kernel,
                n,
                inputs=[
                    matrix,
                    coords,
                    v,
                    effort,
                    load,
                    rates,
                    indices[model],
                    force,
                    speed,
                    codes,
                ],
                device=device,
            )
            groups[model] = (force, rates, matrix, coords, speed)
        status.record(codes, 10)
        return groups, status

    return evaluate
