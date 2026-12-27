# ruff: noqa: UP018
"""Ordered SE(2) cell Jets sharing body motion with planar quadrature points.

The source GVS descriptor retains the original six physical rows so that
designs have a single representation. Only (wz, vx, vy) enter the sweep.
"""

from typing import Any

import warp as wp

from ...common.magnus import magnus_weights
from ...common.planar_inertia import planar_momentum_components
from ...derivative_method import DERIVATIVE_METHOD_AUTODIFF
from ..cells.grid import PlanarCellData, RodCellGrid
from . import planar
from .common import InertiaAction, J, action_entry, model_at, write_projection

wp.set_module_options({"enable_backward": False, "max_unroll": 1})


@wp.func
def _basis(
    model: Any, grid: PlanarCellData, node: int, segment: int, cell: int, local: int
):
    """Read both authored samples or the current length-dependent physical Jets."""
    first = J.constant_vec3(grid.basis[node, 0, local])
    second = J.constant_vec3(grid.basis[node, 1, local])
    if cell >= 0 and model.link_local_to_global[segment, local] >= 0:
        axis = model.link_basis_rows[segment, local] - 2
        item = segment * model.cells + cell
        first[axis] = model.link_basis_z1_values[item, local]
        second[axis] = model.link_basis_z2_values[item, local]
    return first, second


@wp.kernel
def _local(
    models: Any,
    grid: PlanarCellData,
    q: wp.array2d[J.scalar],
    v: wp.array2d[J.scalar],
    operators: wp.array2d[planar.PlanarMotionJet],
    rates: wp.array2d[J.vec3],
    columns: wp.array3d[J.vec3],
):
    """Differentiate both Gauss samples, including the second time derivative."""
    e, node = wp.tid()
    model = model_at(models, e)
    source = grid.sources[node][0]
    segment = source // (model.cells + 1)
    cell = source % (model.cells + 1) - 1
    length = J.constant(wp.float64(1.0))
    if cell >= 0:
        length = (
            model.segment_lengths[segment]
            * model.cell_widths[segment * model.cells + cell]
        )
    x = J.constant_vec3(grid.reference[node, 0])
    y = J.constant_vec3(grid.reference[node, 1])
    u, w = J.vec3(), J.vec3()
    for i in range(grid.columns.shape[1]):
        idx = grid.columns[node, i]
        a, b = _basis(model, grid, node, segment, cell, i)
        x += a * q[e, idx]
        y += b * q[e, idx]
        u += a * v[e, idx]
        w += b * v[e, idx]
    h, k = magnus_weights(length)
    omega = h * (x + y) + k * planar._bracket(x, y)
    rate = h * (u + w) + k * (planar._bracket(u, y) + planar._bracket(x, w))
    curvature = wp.float64(2.0) * k * planar._bracket(u, w)
    coeff = planar.rotation_coefficients(
        omega[0].value,
        wp.float64(0.0),
        model.derivative_method == DERIVATIVE_METHOD_AUTODIFF,
    )
    op = planar.motion_operator(
        omega, rate, wp.float64(1.0), coeff, model.derivative_method
    )
    operators[e, node] = planar.PlanarMotionJet(
        op.transform, op.tangent, op.bias + op.tangent * curvature
    )
    rates[e, node] = rate
    for i in range(grid.columns.shape[1]):
        first, second = _basis(model, grid, node, segment, cell, i)
        columns[e, node, i] = h * (first + second) + k * (
            planar._bracket(first, y) + planar._bracket(x, second)
        )


@wp.func
def _mass(model: Any, item: int, x: J.vec3):
    """Apply the planar submatrix of a diagonal or full sectional inertia."""
    result = J.vec3()
    if item >= 0:
        for i in range(3):
            if model.weighted_masses.shape[1] == 6:
                result[i] = model.weighted_masses[item, i + 2] * x[i]
            else:
                entry = J.scalar()
                for j in range(3):
                    entry += model.weighted_masses[item, (i + 2) * 6 + j + 2] * x[j]
                result[i] = entry
    return result


@wp.kernel
def _propagate(
    models: Any,
    grid: PlanarCellData,
    q: wp.array2d[J.scalar],
    v: wp.array2d[J.scalar],
    operators: wp.array2d[planar.PlanarMotionJet],
    rates: wp.array2d[J.vec3],
    columns: wp.array3d[J.vec3],
    history: wp.array3d[J.vec3],
    forces: wp.array3d[J.vec3],
):
    """Propagate all body Jacobian columns, bias and gravity in parallel."""
    e, col = wp.tid()
    model = model_at(models, e)
    n = v.shape[1]
    value, acc = planar.initial_column(grid, q, v, e, col)
    span = wp.vec3i()
    base = 3 if grid.floating else 0
    if col >= base and col < n:
        span = grid.ranges[col - base]
    for node in range(operators.shape[1]):
        rate = J.vec3()
        if col == n:
            rate = rates[e, node]
        elif node >= span[0] and node < span[0] + span[1]:
            rate = columns[e, node, span[2]]
        value, acc = planar._point_motion(
            operators[e, node], value, acc, rate, col == n
        )
        item = grid.sources[node][1]
        force = _mass(model, item, value)
        if col == n:
            z, x, y = planar_momentum_components(value, force)
            force = _mass(model, item, acc) + J.make_vec3(z, x, y)
        if col < n:
            history[e, col, node] = value
        forces[e, col, node] = force


@wp.kernel
def _project(
    models: Any,
    history: wp.array3d[J.vec3],
    forces: wp.array3d[J.vec3],
    action: InertiaAction,
    states: int,
    inertia: wp.array3d[wp.float64],
    bias: wp.array2d[wp.float64],
    gravity: wp.array2d[wp.float64],
    dinertia: wp.array3d[wp.float64],
    dbias: wp.array2d[wp.float64],
    dgravity: wp.array2d[wp.float64],
):
    """Contract body columns with each wrench, including optional inertia actions."""
    index, i, slot = wp.tid()
    n = history.shape[1]
    row = index
    if not dgravity:
        row = index * (history.shape[0] // states)
    state = row // (history.shape[0] // states)
    col = slot
    if not inertia:
        col = n + slot
        if not bias:
            col = n + 1
    total = J.scalar()
    for node in range(history.shape[2]):
        wrench = J.vec3()
        if bias:
            wrench = forces[row, col, node]
        if col == n + 1 and action.vector:
            for j in range(n):
                wrench -= forces[row, j, node] * action_entry(action, state, row, j)
        total += wp.dot(history[row, i, node], wrench)
    write_projection(
        index, i, col, total, inertia, bias, gravity, dinertia, dbias, dgravity
    )


def schedule(
    record, model, q, v, outputs, states, *, grid: RodCellGrid, action, primal=None
):
    """Share the sampled motion across terms, products and implicit solves."""
    rows, n = v.shape
    data = grid.data
    nodes = data.lengths.shape[0]

    def allocate(dtype, *shape):
        return wp.empty((rows, *shape), dtype=dtype, device=q.device)

    ops = allocate(planar.PlanarMotionJet, nodes)
    rates = allocate(J.vec3, nodes)
    columns = allocate(J.vec3, nodes, data.columns.shape[1])
    history = allocate(J.vec3, n, nodes)
    forces = allocate(J.vec3, n + 2, nodes)
    record(_local, ops.shape, data, q, v, ops, rates, columns)
    record(_propagate, (rows, n + 2), data, q, v, ops, rates, columns, history, forces)
    if primal is not None:
        terms, solve = primal
        record(
            _project,
            (states, n, n + 2),
            history,
            forces,
            InertiaAction(),
            states,
            terms.inertia,
            terms.bias,
            terms.gravity,
            None,
            None,
            None,
        )
        record(solve)
    record(
        _project,
        (rows, n, outputs.columns),
        history,
        forces,
        action if action is not None else InertiaAction(),
        states,
        *outputs,
    )
    return history, forces
