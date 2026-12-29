"""Device resident constraint assembly and projection using Warp."""

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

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
from ...status import OPERATION_IDS
from .. import commands as submit
from ..mechanics.frame_response import frame_response
from ..mechanics.inertia_solve import EffectiveInertiaFactors
from ..mechanics.workspace import allocate_step_workspace, runtime_workspace
from ..status import WarpStatus
from .kernels import closure_kernel, coordinate_kernel, rates_kernel, solve_kernel
from .projection import accept_correction_kernel, check_position_kernel

if TYPE_CHECKING:
    from ...runtime import ModelRuntime


def _constraint_kinematics(
    params: Parameters, state: State, owners: tuple, *, with_bias: bool = False
) -> tuple[wp.array, wp.array, wp.array]:
    """Stack frame and scalar coordinate rows on the runtime device.

    Args:
        params: Physical fields.
        state: Trial configuration and velocity.
        owners: Ordered declarations.
        with_bias: Compute convective acceleration.

    Returns:
        Position residuals, tangent columns and convective acceleration.
    """
    runtime = state.runtime
    model = next(iter(runtime.groups))
    count = sum(map(width, owners))
    gap = wp.empty((runtime.num_worlds, count), dtype=wp.float64, device=runtime.device)
    jac = wp.empty(
        (*gap.shape, model.num_generalized_velocities),
        dtype=wp.float64,
        device=runtime.device,
    )
    submit.zero(jac)
    bias = wp.empty_like(gap)
    submit.zero(bias)
    row = 0
    frames = {}
    for entry in owners:
        for frame in (entry.first, entry.second) if isinstance(entry, Closure) else ():
            if frame not in frames:
                frames[frame] = frame_response(
                    params, state, frame, compute_bias=with_bias
                )
        if isinstance(entry, Closure):
            first, left, va, ba = frames[entry.first]
            second, right, vb, bb = frames[entry.second]
            submit.launch_worlds(
                runtime,
                closure_kernel,
                runtime.num_worlds,
                inputs=[
                    first,
                    second,
                    left,
                    right,
                    va,
                    vb,
                    ba,
                    bb,
                    bias,
                    entry.kind == "weld",
                    row,
                    gap,
                    jac,
                ],
            )
        else:
            column = model[entry.coordinate]
            submit.launch_worlds(
                runtime,
                coordinate_kernel,
                runtime.num_worlds,
                inputs=[
                    state.q,
                    column.q.start,
                    column.v.start,
                    wp.float64(entry.target),
                    row,
                    gap,
                    jac,
                ],
            )
        row += width(entry)
    return gap, jac, bias


def equations(params: Parameters, state: State, owners: tuple) -> EquationBlock:
    """Evaluate the equations using the spatial acceleration of each frame.

    Args:
        params: Physical fields.
        state: Current state.
        owners: Ordered declarations.

    Returns:
        All physical equations in declaration order.
    """
    gap, jac, bias = _constraint_kinematics(params, state, owners, with_bias=True)
    rate = wp.empty_like(gap)
    if gap.size:
        submit.launch(
            rates_kernel,
            gap.shape,
            inputs=[jac, state.v, rate],
            device=state.runtime.device,
        )
    return EquationBlock(gap, rate, jac, bias)


def _solve(
    runtime: "ModelRuntime",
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
    position_tolerance: float | None = None,
) -> ConstraintResult:
    """Solve a batched response problem and record inconsistent rows.

    Args:
        runtime: Owner of the CPU worker pool.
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
        position_tolerance: Override the final position check only.

    Returns:
        Correction result with forces and rank.
    """
    worlds, count = gap.shape
    device = free.device
    system = wp.empty(
        (worlds, count, count + int(mode == 1)), dtype=wp.float64, device=device
    )
    reaction = wp.empty_like(gap)
    force = wp.empty(free.shape, dtype=wp.float64, device=device)
    rank = wp.empty(worlds, dtype=int, device=device)
    num_dependent_rows = wp.empty_like(rank)
    codes = wp.empty_like(rank)
    tolerance = 1.0e-11 if free.dtype == wp.float64 else 3.0e-5
    if out is None:
        out = wp.empty_like(free)
    submit.launch_worlds(
        runtime,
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
            wp.float64(position_tolerance or tolerance),
            system,
            reaction,
            force,
            rank,
            num_dependent_rows,
            codes,
            out,
        ],
    )
    if mode != 1:
        status.record(codes, OPERATION_IDS["constraint_dynamics"])
    return ConstraintResult(
        out, ConstraintRows(owners, reaction), force, rank, num_dependent_rows
    )


def _response(
    params: Parameters, state: State, jac: wp.array, **options: Any
) -> tuple[wp.array, wp.array, WarpStatus]:
    """Apply the selected inertia inverse to all transposed rows.

    Args:
        params: Physical fields.
        state: State at the evaluation point.
        jac: Constraint Jacobian.
        **options: Optional load, implicit method and solve storage.

    Returns:
        Free acceleration, response columns and diagnostics.
    """
    runtime = state.runtime
    model = next(iter(runtime.groups))
    if options.get("workspace") is None:
        method = options.get("implicit_integrator")
        options["workspace"] = (
            allocate_step_workspace(method)
            if method
            else runtime_workspace(runtime, "forward_dynamics")
        )
    free, status = runtime.query("forward_dynamics").evaluate(params, state, **options)
    factors = EffectiveInertiaFactors.from_workspace(
        options["workspace"].groups[model], copy=False
    )
    response = wp.empty_like(jac)
    factors.solve_generalized_loads(
        jac, response, max_concurrent_loads=runtime.max_concurrent_loads
    )
    return free, response, status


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
    block = equations(params, state, owners)
    free, response, status = _response(params, state, block.jacobian, **options)
    return _solve(
        state.runtime,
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
    params: Parameters,
    state: State,
    owners: tuple,
    max_iterations: int,
    tolerance: float,
) -> tuple[State, WarpStatus]:
    """Apply tangent corrections and project the final velocity.

    Args:
        params: Physical fields.
        state: Initial guess.
        owners: Ordered declarations.
        max_iterations: Maximum position corrections per world.
        tolerance: Absolute position tolerance in each row's units.

    Returns:
        Projected state and consistency check.
    """
    runtime = state.runtime
    status = runtime.status()
    worlds = runtime.num_worlds
    q = wp.empty_like(state.q)
    submit.copy(q, state.q)
    state = shifted(state, q, state.v)
    counts = wp.empty(worlds, dtype=int, device=runtime.device)
    active = wp.empty_like(counts)
    running = wp.empty(1, dtype=int, device=runtime.device)
    submit.zero(counts)
    # Reuse exactly the same frame buffers before and inside the graph loop.
    tables = submit.current_tables()
    with submit.prepare(tables) as evaluate:
        gap, jac, drift = _constraint_kinematics(params, state, owners)
        submit.zero(running)
        bilateral = gap.shape[1]
        submit.launch(
            check_position_kernel,
            worlds,
            inputs=[
                gap,
                bilateral,
                wp.float64(tolerance),
                max_iterations,
                counts,
                active,
                running,
            ],
            device=runtime.device,
        )
    for command in evaluate:
        submit.execute(command)
    with submit.prepare(tables) as correct:
        delta = _solve(
            runtime, owners, jac, jac, state.v, gap, gap, 1, 0.0, status
        ).acceleration
        candidate = runtime.retract_configuration(q, delta)
        submit.launch(
            accept_correction_kernel,
            worlds,
            inputs=[q, candidate, counts, active],
            device=runtime.device,
        )
    submit.repeat_while(running, correct + evaluate, max_iterations)
    response = jac
    if state.v.shape[1] > 1:
        _, response, status = _response(params, state, jac, status=status)
    velocity = _solve(
        runtime,
        owners,
        jac,
        response,
        state.v,
        drift,
        gap,
        2,
        0.0,
        status,
        position_tolerance=tolerance,
    ).acceleration
    return shifted(state, state.q, velocity), status


def force_response(
    params: Parameters, state: State, factors: EffectiveInertiaFactors
) -> Callable[[wp.array], wp.array]:
    """Retain the bilateral projection for a symmetric load derivative.

    Args:
        params: Physical parameters at the linearization.
        state: State at the linearization.
        factors: Independent factors of the inertia.

    Returns:
        A map from free responses to constrained responses.
    """
    runtime = state.runtime
    owners = runtime._constraints(params, state)
    gap, jac, _ = _constraint_kinematics(params, state, owners)
    response = wp.empty_like(jac)
    factors.solve_generalized_loads(
        jac, response, max_concurrent_loads=runtime.max_concurrent_loads
    )
    zeros = wp.zeros_like(gap)

    def apply(free: wp.array) -> wp.array:
        """Remove motion normal to the constraint surface.

        Args:
            free: Unconstrained acceleration derivative.

        Returns:
            Tangent acceleration derivative.
        """
        return _solve(
            state.runtime,
            owners,
            jac,
            response,
            free,
            zeros,
            zeros,
            0,
            0.0,
            runtime.status(),
        ).acceleration

    return apply
