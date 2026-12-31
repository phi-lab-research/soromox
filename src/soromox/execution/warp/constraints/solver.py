# ruff: noqa: UP018
"""Constraint response assembly and simultaneous solves."""

from typing import TYPE_CHECKING, Any

import warp as wp

from ...arrays import Parameters, State
from .. import commands as submit
from ..math.linear_algebra import factor_ldl_entry, solve_ldl
from ..mechanics.inertia_solve import EffectiveInertiaFactors
from ..mechanics.queries import factor_inertia
from ..mechanics.workspace import allocate_step_workspace, runtime_workspace
from ..status import WarpStatus
from .active_set import _select_pivot

if TYPE_CHECKING:
    from ...runtime import ModelRuntime


@wp.func
def _factor_response(
    w: int,
    jacobian: wp.array3d[wp.float64],
    response: wp.array3d[wp.float64],
    active: wp.array2d[int],
    regularization: wp.float64,
    tolerance: wp.float64,
    system: wp.array3d[wp.float64],
) -> int:
    """Factor the constraint response with optional diagonal compliance.

    Args:
        w: World index.
        jacobian: Physical tangent rows.
        response: Mechanical response columns.
        active: Binding rows for each world.
        regularization: Diagonal compliance.
        tolerance: Relative threshold for an unregularized pivot.
        system: In place LDL factors.

    Returns:
        Number of independent pivots of the factored system.
    """
    rank = int(0)
    n = jacobian.shape[2]
    for i in range(jacobian.shape[1]):
        for j in range(i + 1):
            value = wp.float64(0.0)
            for k in range(n):
                value += jacobian[w, i, k] * response[w, j, k]
            if active[w, i] == 0 or active[w, j] == 0:
                value = wp.float64(0.0)
            rank += factor_ldl_entry(system, w, i, j, value, regularization, tolerance)
    return rank


@wp.func
def _solve_world(
    w: int,
    jacobian: wp.array3d[wp.float64],
    response: wp.array3d[wp.float64],
    free: wp.array2d[Any],
    error: wp.array2d[wp.float64],
    position: wp.array2d[wp.float64],
    speed: wp.array2d[wp.float64],
    bilateral: int,
    active: wp.array2d[int],
    mode: int,
    regularization: wp.float64,
    tolerance: wp.float64,
    position_tolerance: wp.float64,
    system: wp.array3d[wp.float64],
    reaction: wp.array2d[wp.float64],
    force: wp.array2d[wp.float64],
    rank: wp.array[int],
    num_dependent_rows: wp.array[int],
    codes: wp.array[int],
    out: wp.array2d[Any],
) -> None:
    """Eliminate independent rows and check all original residuals.

    Args:
        w: World index.
        jacobian: Constraint Jacobian.
        response: Transposed response columns.
        free: Free acceleration or velocity.
        error: Acceleration bias or position residual.
        position: Final position error for velocity projection.
        speed: Relative speeds for acceleration eligibility.
        bilateral: Leading equality row count.
        active: Current active rows.
        mode: Zero for dynamics, one for position, two for velocity, three for impulses.
        regularization: Diagonal compliance.
        tolerance: Relative numerical threshold.
        position_tolerance: Maximum final position violation.
        system: Symmetric elimination workspace.
        reaction: Row multipliers.
        force: Generalized reaction.
        rank: Independent equation count.
        num_dependent_rows: Active rows left after subtracting the physical rank.
        codes: Per-world numerical failures.
        out: Corrected acceleration, displacement or velocity.

    Returns:
        None. Write device outputs in place.
    """
    count = jacobian.shape[1]
    n = jacobian.shape[2]
    zero = wp.float64(0.0)
    for i in range(count):
        active[w, i] = int(i < bilateral)
    if bilateral == 0 and mode != 1:
        separated = bool(True)
        for i in range(count):
            if not (position[w, i] > tolerance):
                separated = False
        if separated:
            for k in range(n):
                out[w, k] = free[w, k]
                force[w, k] = zero
            for i in range(count):
                reaction[w, i] = zero
            rank[w] = 0
            num_dependent_rows[w] = 0
            codes[w] = 0
            return
    for _iteration in range(2 * (count - bilateral) + 2):
        rank[w] = 0
        codes[w] = 0
        for i in range(count):
            residual = wp.float64(0.0) if mode == 2 else error[w, i]
            if mode != 1:
                for k in range(n):
                    residual += jacobian[w, i, k] * wp.float64(free[w, k])
            if active[w, i] == 0:
                residual = wp.float64(0.0)
            reaction[w, i] = -residual
        rank[w] = _factor_response(
            w, jacobian, response, active, regularization, tolerance, system
        )
        solve_ldl(w, system, reaction, mode == 1 and rank[w] < count)
        pivot = _select_pivot(
            w,
            jacobian,
            response,
            free,
            error,
            position,
            speed,
            bilateral,
            active,
            mode,
            tolerance,
            position_tolerance,
            reaction,
        )
        if pivot < 0:
            break
        active[w, pivot] = 1 - active[w, pivot]
        codes[w] = 3
    if regularization > zero:
        # Compliance can make duplicate rows invertible. Report the rank
        # of the physical equations using the now disposable factor storage.
        rank[w] = _factor_response(
            w, jacobian, response, active, zero, tolerance, system
        )
    rows = int(0)
    for i in range(count):
        rows += active[w, i]
    num_dependent_rows[w] = rows - rank[w]
    for k in range(n):
        corrected = wp.float64(0.0)
        if mode != 1:
            corrected = wp.float64(free[w, k])
        applied = wp.float64(0.0)
        for i in range(count):
            corrected += response[w, i, k] * reaction[w, i]
            applied += jacobian[w, i, k] * reaction[w, i]
        out[w, k] = type(free[w, k])(corrected)
        force[w, k] = applied
    for i in range(count):
        check = regularization * reaction[w, i]
        if mode != 2:
            check += error[w, i]
        if mode == 2 and (
            not wp.isfinite(position[w, i])
            or position[w, i] < -position_tolerance
            or (i < bilateral and position[w, i] > position_tolerance)
        ):
            codes[w] = 3
        if active[w, i] == 0:
            continue
        scale = wp.float64(1.0) + wp.abs(check)
        for k in range(n):
            entry = jacobian[w, i, k] * wp.float64(out[w, k])
            scale += wp.abs(entry)
            check += entry
        if not wp.isfinite(check) or wp.abs(check) > tolerance * scale:
            codes[w] = 3


@wp.kernel(enable_backward=False)
def solve_constraint_rows_kernel(
    first_world: int,
    jacobian: wp.array3d[wp.float64],
    response: wp.array3d[wp.float64],
    free: wp.array2d[Any],
    error: wp.array2d[wp.float64],
    position: wp.array2d[wp.float64],
    speed: wp.array2d[wp.float64],
    bilateral: int,
    active: wp.array2d[int],
    mode: int,
    regularization: wp.float64,
    tolerance: wp.float64,
    position_tolerance: wp.float64,
    system: wp.array3d[wp.float64],
    reaction: wp.array2d[wp.float64],
    force: wp.array2d[wp.float64],
    rank: wp.array[int],
    num_dependent_rows: wp.array[int],
    codes: wp.array[int],
    out: wp.array2d[Any],
) -> None:
    """Eliminate independent rows and check all original residuals.

    Args:
        first_world: First row assigned to this launch.
        jacobian: Constraint Jacobian.
        response: Transposed response columns.
        free: Free acceleration or velocity.
        error: Acceleration bias or position residual.
        position: Final position error for velocity projection.
        speed: Relative speeds for acceleration eligibility.
        bilateral: Leading equality row count.
        active: Current active rows.
        mode: Zero for dynamics, one for position, two for velocity, three for impulses.
        regularization: Diagonal compliance.
        tolerance: Relative numerical threshold.
        position_tolerance: Maximum final position violation.
        system: Symmetric elimination workspace.
        reaction: Row multipliers.
        force: Generalized reaction.
        rank: Independent equation count.
        num_dependent_rows: Active rows left after subtracting the physical rank.
        codes: Per-world numerical failures.
        out: Corrected acceleration, displacement or velocity.

    Returns:
        None. Write device outputs in place.
    """
    _solve_world(
        first_world + wp.tid(),
        jacobian,
        response,
        free,
        error,
        position,
        speed,
        bilateral,
        active,
        mode,
        regularization,
        tolerance,
        position_tolerance,
        system,
        reaction,
        force,
        rank,
        num_dependent_rows,
        codes,
        out,
    )


def _solve_rows(
    runtime: "ModelRuntime",
    bilateral: int,
    jacobian: wp.array,
    response: wp.array,
    free: wp.array,
    error: wp.array,
    gap: wp.array,
    mode: int,
    regularization: float,
    out: wp.array | None = None,
    speed: wp.array | None = None,
    position_tolerance: float | None = None,
    world_batch: submit.WorldBatch | None = None,
) -> tuple[wp.array, wp.array, wp.array, wp.array, wp.array, wp.array]:
    """Solve a batched response problem and record inconsistent rows.

    Args:
        runtime: Owner of the CPU worker pool.
        bilateral: Number of leading equality rows.
        jacobian: Tangent rows.
        response: Transposed response columns.
        free: Input acceleration or velocity.
        error: Acceleration bias or position errors.
        gap: Position errors.
        mode: Dynamics, position or velocity projection.
        regularization: Diagonal compliance.
        out: Optional caller storage.
        speed: Relative speeds at the current configuration.
        position_tolerance: Override the final position check only.
        world_batch: Pending factorization and response operations for the same rows.

    Returns:
        Corrections, multipliers, forces, ranks, dependent counts and status codes.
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
    inputs = [
        jacobian,
        response,
        free,
        error,
        gap,
        gap if speed is None else speed,
        bilateral,
        wp.empty(gap.shape, dtype=int, device=device),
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
    ]
    if world_batch is not None:
        world_batch.launch(solve_constraint_rows_kernel, inputs=inputs)
        world_batch.finish()
    else:
        submit.launch_worlds(
            runtime, solve_constraint_rows_kernel, worlds, inputs=inputs, block_dim=32
        )
    return out, reaction, force, rank, num_dependent_rows, codes


@wp.kernel(enable_backward=False)
def check_unilateral_gaps_kernel(
    gaps: wp.array2d[wp.float64], tolerance: wp.float64, required: wp.array[int]
) -> None:
    """Request the instantaneous response if any bound may be active.

    Args:
        gaps: Signed distances to the bounds.
        tolerance: Activation tolerance used by the row solver.
        required: Shared integer cleared before launch.

    Returns:
        None. Keep nonfinite rows on the diagnostic path.
    """
    w = wp.tid()
    for i in range(gaps.shape[1]):
        if not (wp.isfinite(gaps[w, i]) and gaps[w, i] > tolerance):
            wp.atomic_max(required, 0, 1)
            break


def _response(
    params: Parameters,
    state: State,
    jacobian: wp.array,
    *,
    unilateral_gaps: wp.array | None = None,
    inertia_only: bool = False,
    world_batch: submit.WorldBatch | None = None,
    **options: Any,
) -> tuple[wp.array | None, wp.array, WarpStatus]:
    """Apply the selected inertia inverse to all transposed rows.

    Args:
        params: Physical fields.
        state: State at the evaluation point.
        jacobian: Constraint Jacobian.
        unilateral_gaps: Signed gaps for a purely unilateral instantaneous solve.
        inertia_only: Factor physical inertia for velocity projection or impulses.
        world_batch: Optional ordered kernel launches for the same worlds.
        **options: Optional load, implicit method and solve storage.

    Returns:
        Optional free acceleration, response columns and diagnostics.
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
    if inertia_only:
        free, status = None, options["status"]
    else:
        free, status = runtime.query("forward_dynamics").evaluate(
            params, state, **options
        )
    group = options["workspace"].groups[model]
    response = wp.empty_like(jacobian)

    def solve_rows() -> None:
        """Apply retained factors to all row loads before workspace reuse.

        Returns:
            None. Write the inverse inertia products into response.
        """
        if inertia_only:
            factor_inertia(group, params, state, status, world_batch)
        factors = EffectiveInertiaFactors.from_workspace(group, copy=False)
        factors.solve_generalized_loads(
            jacobian,
            response,
            max_concurrent_loads=runtime.max_concurrent_loads,
            world_batch=world_batch,
        )

    if unilateral_gaps is None:
        solve_rows()
    else:
        required = wp.empty(1, dtype=int, device=runtime.device)
        submit.zero(required)
        submit.launch(
            check_unilateral_gaps_kernel,
            runtime.num_worlds,
            inputs=[
                unilateral_gaps,
                wp.float64(1.0e-11 if runtime.dtype == "float64" else 3.0e-5),
                required,
            ],
            device=runtime.device,
        )
        # The row solver returns the input for strictly separated worlds
        # without reading any response columns. Never skip an event solve.
        tables = submit.current_tables()
        with submit.prepare(tables) as commands:
            solve_rows()
        submit.execute_if(required, commands)
    return free, response, status
