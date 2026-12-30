"""Device resident constraint assembly and projection using Warp."""

from collections.abc import Callable
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

import warp as wp

from ....model import (
    Closure,
    ContactConstraint,
    Model,
    TransmissionConstraint,
)
from ...arrays import Parameters, State
from ...constraints import (
    ConstraintResult,
    ConstraintRows,
    EquationBlock,
    is_unilateral,
    shifted,
    width,
)
from ...queries import UnsupportedQueryError
from ...status import OPERATION_IDS
from .. import commands as submit
from .. import groups
from ..mechanics.frame_response import frame_response
from ..mechanics.inertia_solve import EffectiveInertiaFactors
from ..mechanics.workspace import Workspace, allocate_step_workspace, runtime_workspace
from ..operands import gather
from ..status import WarpStatus
from .kernels import (
    closure_kernel,
    contact_kernel,
    coordinate_kernel,
    freeze_reactions_kernel,
    impact_base_kernel,
    product_kernel,
    project_interval_kernel,
    rates_kernel,
    resolve_impacts_kernel,
    solve_kernel,
    transmission_kernel,
)
from .projection import accept_correction_kernel, check_position_kernel

if TYPE_CHECKING:
    from ...runtime import ModelRuntime

# Eager derivative recordings need the observed number of events. Normal
# integration and captured steps keep the counts entirely on the device.
observe_impacts: ContextVar[Callable[[wp.array], None] | None] = ContextVar(
    "observe_impacts", default=None
)


def _constraint_kinematics(
    params: Parameters, state: State, owners: tuple, *, with_bias: bool = False
) -> tuple[wp.array, wp.array, wp.array, wp.array]:
    """Stack frame and scalar coordinate rows on the runtime device.

    Args:
        params: Physical fields.
        state: Trial configuration and velocity.
        owners: Ordered declarations.
        with_bias: Request transmission acceleration for dynamics or row extraction.

    Returns:
        Position residuals, tangent columns, convective acceleration and prescribed gap rates.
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
    bias = wp.empty_like(gap)
    submit.zero(bias)
    drift = wp.empty_like(gap)
    submit.zero(drift)
    submit.zero(jac)
    transmissions = None
    row = 0
    frames = {}
    for entry in owners:
        for frame in (
            (entry.first, entry.second)
            if isinstance(entry, Closure)
            else (entry.frame,)
            if isinstance(entry, ContactConstraint)
            else ()
        ):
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
        elif isinstance(entry, ContactConstraint):
            pose, columns, _, acceleration = frames[entry.frame]
            submit.launch_worlds(
                runtime,
                contact_kernel,
                runtime.num_worlds,
                inputs=[
                    pose,
                    columns,
                    acceleration,
                    bias,
                    wp.vec3d(*entry.normal),
                    wp.float64(entry.offset),
                    state.time,
                    wp.float64(entry.normal_speed),
                    drift,
                    row,
                    gap,
                    jac,
                ],
            )
        elif isinstance(entry, TransmissionConstraint):
            if transmissions is None:
                acceleration_bias = None
                if with_bias:
                    acceleration_bias = wp.empty(
                        (runtime.num_worlds, model.num_efforts),
                        dtype=wp.float64,
                        device=runtime.device,
                    )
                    submit.zero(acceleration_bias)
                transmissions = runtime.query("actuation_matrix").evaluate(
                    params,
                    state,
                    None,
                    None,
                    compute_efforts=False,
                    acceleration_bias=acceleration_bias,
                )[0][model]
            index = model[entry.actuator].effort.start + entry.channel
            submit.launch_worlds(
                runtime,
                transmission_kernel,
                runtime.num_worlds,
                inputs=[
                    transmissions.transmission_coordinates,
                    transmissions.actuation_matrix,
                    acceleration_bias,
                    bias,
                    index,
                    wp.float64(entry.target),
                    -1 if entry.relation == "upper" else 1,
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
                    -1 if entry.relation == "upper" else 1,
                    wp.float64(entry.target),
                    row,
                    gap,
                    jac,
                ],
            )
        row += width(entry)
    return gap, jac, bias, drift


def equations(params: Parameters, state: State, owners: tuple) -> EquationBlock:
    """Evaluate the equations using the spatial acceleration of each frame.

    Args:
        params: Physical fields.
        state: Current state.
        owners: Ordered declarations.

    Returns:
        All physical equations in declaration order.
    """
    gap, jac, bias, drift = _constraint_kinematics(
        params, state, owners, with_bias=True
    )
    rate = drift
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
    speed: wp.array | None = None,
    fixed_rows: bool = False,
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
        speed: Relative speeds at the current configuration.
        fixed_rows: Hold the selected reactions fixed during differentiation.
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
            gap if speed is None else speed,
            count
            if fixed_rows
            else sum(width(x) for x in owners if not is_unilateral(x)),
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
) -> tuple[ConstraintResult | dict[Model, ConstraintResult], WarpStatus]:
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
    if len(state.runtime.groups) > 1:
        return _group_dynamics(params, state, regularization, options)
    result, status, _, _ = _solve_dynamics(
        params, state, owners, regularization, **options
    )
    return result, status


def _solve_dynamics(
    params: Parameters,
    state: State,
    owners: tuple,
    regularization: float,
    **options: Any,
) -> tuple[ConstraintResult, WarpStatus, EquationBlock, wp.array]:
    """Expose the physical rows and response used by the primal solve.

    Args:
        params: Physical fields.
        state: Mechanical state.
        owners: Constraint declarations.
        regularization: Diagonal compliance.
        **options: Free dynamics operands and workspace.

    Returns:
        Constrained acceleration diagnostics, physical equations and response columns.
    """
    block = equations(params, state, owners)
    free, response, status = _response(params, state, block.jacobian, **options)
    return (
        _solve(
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
            block.velocity_error,
        ),
        status,
        block,
        response,
    )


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
    submit.zero(status.code)
    if len(runtime.groups) > 1:
        fields = {}
        for group in _local_groups(state):
            corrected, check = group.runtime.project_state(
                group.pack(params),
                group.pack(state),
                max_iterations=max_iterations,
                tolerance=tolerance,
                errors="return",
            )
            groups.transfer_status(check, status, gather=False)
            fields.update(corrected._leaves)
        return State(runtime, fields), status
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
        gap, jac, _, drift = _constraint_kinematics(params, state, owners)
        submit.zero(running)
        bilateral = sum(width(x) for x in owners if not is_unilateral(x))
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
            runtime,
            owners,
            jac,
            jac,
            state.v,
            gap,
            gap,
            1,
            0.0,
            status,
            position_tolerance=tolerance,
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


def _local_groups(state: State) -> list[groups.LayoutGroup]:
    """Keep model identity for public row lookup.

    Args:
        state: Input state.

    Returns:
        Cached groups with one owner per local layout.
    """
    runtime = state.runtime
    if not hasattr(runtime, "_constraint_groups"):
        runtime._constraint_groups = groups.partition(runtime, separate=True)
    return runtime._constraint_groups


def group_equations(params: Parameters, state: State) -> dict[Model, ConstraintRows]:
    """Extract each mechanism's native equation blocks.

    Args:
        params: Physical fields.
        state: Mixed state.

    Returns:
        Per-model rows with local world order.
    """
    return {
        group.runtime.models[0]: group.runtime.constraint_equations(
            group.pack(params), group.pack(state)
        )
        for group in _local_groups(state)
    }


def _group_dynamics(
    params: Parameters, state: State, regularization: float, options: dict
) -> tuple[dict[Model, ConstraintResult], WarpStatus]:
    """Evaluate heterogeneous groups with distinct equation counts.

    Args:
        params: Physical fields.
        state: Mixed state.
        regularization: Diagonal compliance.
        options: Optional generalized force and caller storage.

    Returns:
        Per-model results and global diagnostics.
    """
    runtime = state.runtime
    if (
        options.get("workspace") is not None
        or options.get("implicit_integrator") is not None
    ):
        raise UnsupportedQueryError("Bind constrained step storage per layout")
    status = options.get("status") or runtime.status()
    results = {}
    for group in _local_groups(state):
        local = group.runtime
        model = local.models[0]
        load = options.get("generalized_input")
        if isinstance(load, dict):
            load = load[model]
        elif load is not None and load.shape[0] != 1:
            load = gather(load, runtime.groups[model], None)
        physical = group.pack(params)
        current = group.pack(state)
        dest = options.get("out")
        out = None if dest is None else dest[model]
        if local.has_constraints:
            result, check = dynamics(
                physical,
                current,
                local.constraint_owners[model],
                regularization,
                generalized_input=load,
                out=out,
            )
        else:
            acceleration, check = local.query("forward_dynamics").evaluate(
                physical, current, generalized_input=load, out=out
            )
            result = ConstraintResult(
                acceleration,
                ConstraintRows(
                    (),
                    wp.empty(
                        (local.num_worlds, 0), dtype=wp.float64, device=runtime.device
                    ),
                ),
                wp.zeros_like(acceleration),
                wp.zeros(local.num_worlds, dtype=int, device=runtime.device),
                wp.zeros(local.num_worlds, dtype=int, device=runtime.device),
            )
        results[model] = result
        groups.transfer_status(check, status, gather=False)
    return results, status


def product(jacobian: wp.array, vector: wp.array, transpose: bool) -> wp.array:
    """Apply the Jacobian or a transposed view in packed world order.

    Args:
        jacobian: Physical rows.
        vector: Generalized velocities or multipliers.
        transpose: Map multipliers to forces.

    Returns:
        Product in double precision.
    """
    matrix = jacobian.transpose((0, 2, 1)) if transpose else jacobian
    if (
        vector.device != matrix.device
        or vector.ndim != 2
        or vector.shape[0] not in (1, matrix.shape[0])
        or vector.shape[1] != matrix.shape[2]
    ):
        raise ValueError("Incompatible constraint product")
    result = wp.empty(matrix.shape[:2], dtype=wp.float64, device=matrix.device)
    if result.size:
        submit.launch(
            product_kernel,
            result.shape,
            inputs=[matrix, vector, result],
            device=matrix.device,
        )
    return result


def force_response(
    params: Parameters, state: State, load: wp.array, workspace: Workspace
) -> tuple[wp.array, Callable[[wp.array], wp.array]]:
    """Freeze the smooth active set for the symmetric load derivative.

    Args:
        params: Physical parameters at the linearization.
        state: State at the linearization.
        load: Total applied force.
        workspace: Storage retaining the primal factors.

    Returns:
        Acceleration and a map from free to constrained responses.
    """
    runtime = state.runtime
    owners = runtime._constraints(params, state)
    result, status, block, response = _solve_dynamics(
        params, state, owners, 0.0, generalized_input=load, workspace=workspace
    )
    gap, jac = block.position_error, block.jacobian
    if any(is_unilateral(row) for row in owners):
        codes = wp.empty_like(status.code)
        submit.launch(
            freeze_reactions_kernel,
            runtime.num_worlds,
            inputs=[
                gap,
                block.velocity_error,
                block.acceleration_bias,
                result.acceleration,
                result.reactions.values,
                sum(width(x) for x in owners if not is_unilateral(x)),
                wp.float64(1.0e-11 if runtime.dtype == "float64" else 3.0e-5),
                jac,
                response,
                codes,
            ],
            device=runtime.device,
        )
        status.record(codes, OPERATION_IDS["constraint_dynamics"])
    status.raise_if_failed()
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
            fixed_rows=True,
        ).acceleration

    return result.acceleration, apply


def project_interval(
    trial: State, initial: State | None, lower: float, upper: float
) -> tuple[State, WarpStatus]:
    """Resolve a scalar stop without assembling repeated constraint rows.

    Args:
        trial: Trial state.
        initial: Accepted start for an endpoint, otherwise None.
        lower: Lower bound.
        upper: Upper bound.

    Returns:
        Corrected configuration and velocity with per world diagnostics.
    """
    start = trial if initial is None else initial
    q = wp.empty_like(trial.q)
    v = wp.empty_like(trial.v)
    status = trial.runtime.status()
    submit.zero(status.code)
    codes = wp.empty_like(status.code)
    submit.launch(
        project_interval_kernel,
        q.shape[0],
        inputs=[
            trial.q,
            trial.v,
            trial.time,
            start.q,
            start.v,
            start.time,
            wp.float64(lower),
            wp.float64(upper),
        ],
        outputs=[q, v, codes],
        device=q.device,
    )
    status.record(codes, OPERATION_IDS["constraint_dynamics"])
    return shifted(trial, q, v), status


def resolve_impact(
    params: Parameters, initial: State, trial: State
) -> tuple[State, WarpStatus]:
    """Resolve successive impacts using one initial inertia response.

    Args:
        params: Mechanical inputs.
        initial: Accepted state at the interval start.
        trial: Proposed endpoint before geometric correction.

    Returns:
        Retracted endpoint and sticky per-world diagnostics.
    """
    runtime = initial.runtime
    if len(runtime.groups) > 1:
        status = runtime.status()
        fields = {}
        for group in _local_groups(initial):
            corrected, check = resolve_impact(
                group.pack(params), group.pack(initial), group.pack(trial)
            )
            groups.transfer_status(check, status, gather=False)
            fields.update(corrected._leaves)
        return State(runtime, fields), status
    owners = runtime.constraint_owners[runtime.models[0]]
    if not owners or not is_unilateral(owners[-1]):
        return trial, runtime.status()
    gap, jac, _, speed = _constraint_kinematics(params, initial, owners)
    _, last, _, end_speed = _constraint_kinematics(params, trial, owners)
    for matrix, velocity, rates in (
        (jac, initial.v, speed),
        (last, trial.v, end_speed),
    ):
        submit.launch(
            rates_kernel,
            gap.shape,
            inputs=[matrix, velocity, rates],
            device=runtime.device,
        )
    _, response, status = _response(params, initial, jac)
    worlds, rows = gap.shape
    codes = wp.empty(worlds, dtype=int, device=runtime.device)
    impact_counts = wp.empty_like(codes)
    delta = wp.empty_like(trial.v)
    velocity = wp.empty_like(delta)
    zero = wp.empty_like(delta)
    submit.zero(zero)
    submit.launch(
        resolve_impacts_kernel,
        worlds,
        inputs=[
            initial.time,
            trial.time,
            initial.v,
            trial.v,
            gap,
            speed,
            end_speed,
            wp.empty_like(gap),
            wp.empty(delta.shape, dtype=wp.float64, device=runtime.device),
            jac,
            response,
            sum(width(row) for row in owners if not is_unilateral(row)),
            wp.float64(1e-11 if trial.v.dtype == wp.float64 else 3e-5),
            wp.empty((worlds, rows, rows), dtype=wp.float64, device=runtime.device),
            wp.empty(gap.shape, dtype=int, device=runtime.device),
            wp.empty_like(gap),
            wp.empty_like(gap),
            wp.empty_like(gap),
            wp.empty(delta.shape, dtype=wp.float64, device=runtime.device),
            wp.empty_like(codes),
            wp.empty_like(codes),
            codes,
            zero,
            wp.empty_like(delta),
            velocity,
            delta,
            impact_counts,
        ],
        device=runtime.device,
    )
    if (observe := observe_impacts.get()) is not None:
        observe(impact_counts)
    status.record(codes, OPERATION_IDS["constraint_dynamics"])
    base = wp.empty_like(trial.q)
    submit.launch(
        impact_base_kernel,
        base.shape,
        inputs=[initial.q, trial.q, impact_counts, base],
        device=runtime.device,
    )
    q = runtime.retract_configuration(base, delta)
    return shifted(trial, q, velocity), status
