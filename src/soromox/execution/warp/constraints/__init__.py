"""Device resident constraint assembly and projection using Warp."""

from typing import Any

import warp as wp

from ....model import Closure
from ...arrays import Parameters, State
from ...constraints import (
    ConstraintResult,
    ConstraintRows,
    EquationBlock,
    shifted,
    width,
)
from ..integration.state_updates import add_rate
from ..mechanics.factors import DynamicsFactors
from ..mechanics.workspace import allocate_step_workspace, runtime_workspace
from ..status import WarpStatus
from .kernels import closure_kernel, coordinate_kernel, rates_kernel, solve_kernel


def _geometry(
    params: Parameters, state: State, owners: tuple
) -> tuple[wp.array, wp.array]:
    """Stack frame and scalar coordinate rows on the runtime device.

    Args:
        params: Physical fields.
        state: Trial configuration and velocity.
        owners: Ordered declarations.

    Returns:
        Position residuals and tangent columns.
    """
    run = state.runtime
    model = next(iter(run.groups))
    count = sum(map(width, owners))
    gap = wp.empty((run.num_worlds, count), dtype=wp.float64, device=run.device)
    jac = wp.zeros(
        (*gap.shape, model.num_generalized_velocities),
        dtype=wp.float64,
        device=run.device,
    )
    row = 0
    for entry in owners:
        if isinstance(entry, Closure):
            frames = [
                query(params, state, f, errors="return")[0]
                for query in (run.forward_kinematics, run.jacobian)
                for f in (entry.first, entry.second)
            ]
            wp.launch(
                closure_kernel,
                run.num_worlds,
                inputs=[*frames, entry.kind == "weld", row, gap, jac],
                device=run.device,
            )
        else:
            column = model[entry.coordinate]
            wp.launch(
                coordinate_kernel,
                run.num_worlds,
                inputs=[
                    state.q,
                    column.q.start,
                    column.v.start,
                    wp.float64(entry.target),
                    row,
                    gap,
                    jac,
                ],
                device=run.device,
            )
        row += width(entry)
    return gap, jac


def equations(params: Parameters, state: State, owners: tuple) -> EquationBlock:
    """Evaluate the Jacobian rate by symmetric tangent displacements.

    Args:
        params: Physical fields.
        state: Current state.
        owners: Ordered declarations.

    Returns:
        All physical equations in declaration order.
    """
    run = state.runtime
    gap, jac = _geometry(params, state, owners)
    step = 1.0e-5 if run.dtype == "float64" else 0.003
    plus = minus = jac
    if any(isinstance(entry, Closure) for entry in owners):
        delta = wp.empty_like(state.v)
        displaced = []
        for sign in (1.0, -1.0):
            add_rate(state.v, state.v, sign * step - 1.0, delta)
            q = run.retract_configuration(state.q, delta)
            displaced.append(_geometry(params, shifted(state, q, state.v), owners)[1])
        plus, minus = displaced
    rate = wp.empty_like(gap)
    bias = wp.empty_like(gap)
    if gap.size:
        wp.launch(
            rates_kernel,
            gap.shape,
            inputs=[jac, plus, minus, wp.float64(0.5 / step), state.v, rate, bias],
            device=run.device,
        )
    return EquationBlock(gap, rate, jac, bias)


def _solve(
    owners: tuple,
    jac: wp.array,
    response: wp.array,
    free: wp.array,
    error: wp.array,
    gap: wp.array,
    mode: int,
    regularization: float,
    status: WarpStatus,
    out: wp.array | None = None,
) -> ConstraintResult:
    """Solve a batched response problem and record inconsistent rows.

    Args:
        owners: Ordered declarations.
        jac: Tangent rows.
        response: Transposed response columns.
        free: Input acceleration or velocity.
        error: Acceleration bias or position errors.
        gap: Position errors.
        mode: Dynamics, position or velocity projection.
        regularization: Diagonal compliance.
        status: Sticky diagnostics.
        out: Optional caller storage.

    Returns:
        Correction result with forces and rank.
    """
    worlds, count = gap.shape
    device = free.device
    system = wp.empty((worlds, count, count), dtype=wp.float64, device=device)
    reaction = wp.empty_like(gap)
    force = wp.empty(free.shape, dtype=wp.float64, device=device)
    rank = wp.empty(worlds, dtype=int, device=device)
    codes = wp.empty_like(rank)
    tolerance = 1.0e-11 if free.dtype == wp.float64 else 3.0e-5
    if out is None:
        out = wp.empty_like(free)
    wp.launch(
        solve_kernel,
        worlds,
        inputs=[
            jac,
            response,
            free,
            error,
            gap,
            mode,
            wp.float64(regularization),
            wp.float64(tolerance),
            system,
            reaction,
            force,
            rank,
            codes,
            out,
        ],
        device=device,
    )
    if mode != 1:
        status.record(codes, 506)
    return ConstraintResult(out, ConstraintRows(owners, reaction), force, rank)


def dynamics(
    params: Parameters,
    state: State,
    owners: tuple,
    regularization: float,
    **options: Any,
) -> tuple[ConstraintResult, WarpStatus]:
    """Reuse the retained factorization for the constraint response.

    Args:
        params: Physical fields.
        state: Trial state.
        owners: Ordered declarations.
        regularization: Diagonal compliance.
        **options: Mechanical solve arguments.

    Returns:
        Constrained dynamics and per-world diagnostics.
    """
    run = state.runtime
    model = next(iter(run.groups))
    block = equations(params, state, owners)
    if options.get("workspace") is None:
        method = options.get("implicit_integrator")
        options["workspace"] = (
            allocate_step_workspace(method)
            if method
            else runtime_workspace(run, "forward_dynamics")
        )
    free, status = run.query("forward_dynamics").evaluate(params, state, **options)
    factors = DynamicsFactors.capture(options["workspace"].groups[model])
    response = wp.empty_like(block.jacobian)
    factors.solve_columns(block.jacobian, response)
    return _solve(
        owners,
        block.jacobian,
        response,
        free,
        block.acceleration_bias,
        block.position_error,
        0,
        regularization,
        status,
        options.get("out"),
    ), status


def project(
    params: Parameters, state: State, owners: tuple, iterations: int
) -> tuple[State, WarpStatus]:
    """Apply tangent corrections and project the final velocity.

    Args:
        params: Physical fields.
        state: Initial guess.
        owners: Ordered declarations.
        iterations: Position iteration count.

    Returns:
        Projected state and consistency check.
    """
    run = state.runtime
    status = run.status()
    for _ in range(iterations):
        gap, jac = _geometry(params, state, owners)
        delta = _solve(owners, jac, jac, state.v, gap, gap, 1, 0.0, status).acceleration
        state = shifted(state, run.retract_configuration(state.q, delta), state.v)
    gap, jac = _geometry(params, state, owners)
    velocity = _solve(owners, jac, jac, state.v, gap, gap, 2, 0.0, status).acceleration
    return shifted(state, state.q, velocity), status
