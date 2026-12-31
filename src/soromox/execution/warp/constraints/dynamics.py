# ruff: noqa: UP018
"""Constrained forward dynamics and force derivatives."""

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import warp as wp

from ....model import (
    Model,
)
from ...arrays import Parameters, State
from ...constraints import (
    ConstraintResult,
    ConstraintRows,
    EquationBlock,
    is_unilateral,
    width,
)
from ...queries import UnsupportedQueryError
from ...status import OPERATION_IDS
from .. import groups
from ..mechanics.workspace import Workspace, allocate_step_workspace, runtime_workspace
from ..operands import gather
from ..scheduling import commands as submit
from ..status import WarpStatus
from .active_set import freeze_constraint_reactions_kernel
from .equations import _local_groups, evaluate_equations
from .solver import _response, _solve_rows

if TYPE_CHECKING:
    from ...runtime import ModelRuntime


def _solve_acceleration(
    runtime: "ModelRuntime",
    owners: tuple,
    jacobian: wp.array,
    response: wp.array,
    free: wp.array,
    error: wp.array,
    gap: wp.array,
    regularization: float,
    status: WarpStatus,
    out: wp.array | None = None,
    speed: wp.array | None = None,
    fixed_rows: bool = False,
    world_batch: submit.WorldBatch | None = None,
) -> ConstraintResult:
    """Solve a batched response problem and record inconsistent rows.

    Args:
        runtime: Owner of the CPU worker pool.
        owners: Ordered declarations.
        jacobian: Tangent rows.
        response: Transposed response columns.
        free: Input acceleration or velocity.
        error: Acceleration bias or position errors.
        gap: Position errors.
        regularization: Diagonal compliance.
        status: Sticky diagnostics.
        out: Optional caller storage.
        speed: Relative speeds at the current configuration.
        fixed_rows: Hold the selected reactions fixed during differentiation.
        world_batch: Optional ordered kernel launches for the same worlds.

    Returns:
        Correction result with forces and rank.
    """
    bilateral = (
        gap.shape[1]
        if fixed_rows
        else sum(width(x) for x in owners if not is_unilateral(x))
    )
    out, reaction, force, rank, num_dependent_rows, codes = _solve_rows(
        runtime,
        bilateral,
        jacobian,
        response,
        free,
        error,
        gap,
        0,
        regularization,
        out,
        speed,
        world_batch=world_batch,
    )
    status.record(codes, OPERATION_IDS["constraint_dynamics"])
    return ConstraintResult(
        out, ConstraintRows(owners, reaction), force, rank, num_dependent_rows
    )


def forward_dynamics(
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
    # Only bilateral rows can be submitted without first testing the gaps.
    world_batch = (
        submit.WorldBatch(state.runtime)
        if state.runtime._cpu_pool is not None and not any(map(is_unilateral, owners))
        else None
    )
    initial_response = options.pop("initial_response", None)
    runtime = state.runtime
    if options.get("workspace") is None:
        method = options.get("implicit_integrator")
        options["workspace"] = (
            allocate_step_workspace(method)
            if method
            else runtime_workspace(runtime, "forward_dynamics")
        )
    free, status = runtime.query("forward_dynamics").evaluate(params, state, **options)
    group = options["workspace"].groups[runtime.models[0]]
    block = evaluate_equations(
        params, state, owners, world_batch=world_batch, dynamics_group=group
    )
    retain_physical = (
        initial_response is not None and options.get("implicit_integrator") is None
    )
    gaps = (
        block.position_error
        if not retain_physical and is_unilateral(owners[0])
        else None
    )
    response = _response(
        params,
        state,
        block.jacobian,
        unilateral_gaps=gaps,
        world_batch=world_batch,
        status=status,
        dynamics_group=group,
    )
    if initial_response is not None:
        initial_response.equations = block
        initial_response.response = response if retain_physical else None
    return (
        _solve_acceleration(
            state.runtime,
            owners,
            block.jacobian,
            response,
            free,
            block.acceleration_bias,
            block.position_error,
            regularization,
            status,
            options.get("out"),
            block.velocity_error,
            world_batch=world_batch,
        ),
        status,
        block,
        response,
    )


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
            result, check = forward_dynamics(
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
    gap, jacobian = block.position_error, block.jacobian
    if any(is_unilateral(row) for row in owners):
        codes = wp.empty_like(status.code)
        submit.launch(
            freeze_constraint_reactions_kernel,
            runtime.num_worlds,
            inputs=[
                gap,
                block.velocity_error,
                block.acceleration_bias,
                result.acceleration,
                result.reactions.values,
                sum(width(x) for x in owners if not is_unilateral(x)),
                wp.float64(1.0e-11 if runtime.dtype == "float64" else 3.0e-5),
                jacobian,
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
        return _solve_acceleration(
            state.runtime,
            owners,
            jacobian,
            response,
            free,
            zeros,
            zeros,
            0.0,
            runtime.status(),
            fixed_rows=True,
        ).acceleration

    return result.acceleration, apply
