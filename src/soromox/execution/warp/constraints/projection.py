# ruff: noqa: UP018
"""Bounded Newton corrections and momentum preserving velocity projection."""

from typing import TYPE_CHECKING, Any

import warp as wp

from ...arrays import Parameters, State
from ...constraints import (
    is_unilateral,
    replace_configuration_and_velocity,
    width,
)
from ...status import OPERATION_IDS
from .. import groups
from ..mechanics.queries import factor_inertia, launch_projection_motion
from ..scheduling import commands as submit
from ..status import WarpStatus
from .equations import _constraint_kinematics, _local_groups
from .independent_blocks import ProjectionBlocks, projection_blocks
from .solver import _response, _solve_rows

if TYPE_CHECKING:
    from ...runtime import ModelRuntime


@wp.kernel(enable_backward=False)
def check_constraint_positions_kernel(
    gap: wp.array2d[wp.float64],
    bilateral: int,
    tolerance: wp.float64,
    max_iterations: int,
    counts: wp.array[int],
    active: wp.array[int],
    running: wp.array[int],
) -> None:
    """Request another correction if any world still violates a row.

    Args:
        gap: Signed position errors.
        bilateral: Leading rows requiring two-sided checks.
        tolerance: Maximum absolute violation.
        max_iterations: Per-world correction budget.
        counts: Number of accepted corrections by world.
        active: Worlds requiring a correction.
        running: Shared loop condition, cleared before this kernel.

    Returns:
        None. Set the shared flag and overwrite every active flag.
    """
    w = wp.tid()
    active[w] = 0
    if counts[w] < max_iterations:
        for row in range(gap.shape[1]):
            value = gap[w, row]
            if value < -tolerance or (row < bilateral and value > tolerance):
                active[w] = 1
                wp.atomic_max(running, 0, 1)
                break


@wp.kernel(enable_backward=False)
def accept_projection_correction_kernel(
    q: wp.array2d[Any],
    candidate: wp.array2d[Any],
    counts: wp.array[int],
    active: wp.array[int],
) -> None:
    """Commit only corrections requested by the last position check.

    Args:
        q: Private projection iterate.
        candidate: Retracted configuration.
        counts: Per-world correction counts.
        active: Worlds still being corrected.

    Returns:
        None. Update the iterate and its counters.
    """
    w = wp.tid()
    if active[w] != 0:
        for j in range(q.shape[1]):
            q[w, j] = candidate[w, j]
        counts[w] += 1


def _project_rows(
    runtime: "ModelRuntime",
    blocks: ProjectionBlocks | None,
    bilateral: int,
    jacobian: wp.array,
    response: wp.array,
    velocity: wp.array,
    gap: wp.array,
    status: WarpStatus,
    tolerance: float,
    *,
    position: bool,
    world_batch: submit.WorldBatch | None = None,
) -> wp.array:
    """Apply a position or velocity correction to each independent system.

    Args:
        runtime: Runtime owning the CPU worker pool and device.
        blocks: Optional partition of independent closure equations.
        bilateral: Leading equality row count in the complete model.
        jacobian: Full tangent rows.
        response: Transposed mechanical responses in physical order.
        velocity: Uncorrected world velocities.
        gap: Signed position errors.
        status: Per-world projection diagnostics.
        tolerance: Maximum absolute position violation.
        position: Solve for a configuration correction instead of velocity.
        world_batch: Pending operations on the same worlds.

    Returns:
        Position increments or projected velocities in the original world layout.
    """
    shape = velocity.shape
    if blocks is not None:
        jacobian, response, gap = blocks.pack(jacobian, response, gap)
        velocity = velocity.reshape((jacobian.shape[0], jacobian.shape[2]))
        bilateral = gap.shape[1]
    result, _, _, _, _, codes = _solve_rows(
        runtime,
        bilateral,
        jacobian,
        response,
        velocity,
        gap,
        gap,
        1 if position else 2,
        0.0,
        position_tolerance=tolerance,
        world_batch=world_batch,
    )
    if not position:
        if blocks is not None:
            codes = blocks.merge_codes(codes)
        status.record(codes, OPERATION_IDS["constraint_dynamics"])
    return result.reshape(shape) if blocks is not None else result


def project_state(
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
        return type(state)(runtime, fields), status
    blocks = projection_blocks(runtime, owners) if state.v.is_contiguous else None
    worlds = runtime.num_worlds
    q = wp.empty_like(state.q)
    submit.copy(q, state.q)
    state = replace_configuration_and_velocity(state, q, state.v)
    counts = wp.empty(worlds, dtype=int, device=runtime.device)
    active = wp.empty_like(counts)
    running = wp.empty(1, dtype=int, device=runtime.device)
    submit.zero(counts)
    # Reuse exactly the same frame buffers before and inside the graph loop.
    tables = submit.current_tables()
    projection = tables.projected_inertia
    motion_group = projection.projection_motion if projection is not None else None
    with submit.prepare(tables) as evaluate:
        stages = submit.WorldBatch(runtime)
        if motion_group is not None:
            launch_projection_motion(motion_group, params, state, stages)
        gap, jacobian, _ = _constraint_kinematics(
            params, state, owners, dynamics_group=motion_group, world_batch=stages
        )
        stages.finish()
        submit.zero(running)
        bilateral = sum(width(x) for x in owners if not is_unilateral(x))
        submit.launch(
            check_constraint_positions_kernel,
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
        delta = _project_rows(
            runtime,
            blocks,
            bilateral,
            jacobian,
            jacobian,
            state.v,
            gap,
            status,
            tolerance,
            position=True,
        )
        candidate = runtime._ops.apply_configuration_operation(
            q,
            delta,
            "retract",
            has_free_root=runtime.models[0].spec.root_joint.kind == "free",
        )
        submit.launch(
            accept_projection_correction_kernel,
            worlds,
            inputs=[q, candidate, counts, active],
            device=runtime.device,
        )
    submit.repeat_while(running, correct + evaluate, max_iterations)
    response = jacobian
    world_batch = None
    if state.v.shape[1] > 1:
        # A conditional response or packed row layout has a different work domain.
        if bilateral and blocks is None and runtime._cpu_pool is not None:
            world_batch = submit.WorldBatch(runtime)
        if motion_group is not None:
            factor_inertia(
                motion_group, params, state, status, world_batch, motion_ready=True
            )
        response = _response(
            params,
            state,
            jacobian,
            status=status,
            dynamics_group=motion_group,
            unilateral_gaps=gap if bilateral == 0 else None,
            world_batch=world_batch,
        )
    velocity = _project_rows(
        runtime,
        blocks,
        bilateral,
        jacobian,
        response,
        state.v,
        gap,
        status,
        tolerance,
        position=False,
        world_batch=world_batch,
    )
    return replace_configuration_and_velocity(state, state.q, velocity), status
