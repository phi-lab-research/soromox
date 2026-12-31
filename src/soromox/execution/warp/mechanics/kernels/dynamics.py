# ruff: noqa: UP018
"""Fused dynamics kernels for open trees."""

import warp as wp

from ....status import OPERATION_IDS, StatusCode
from ..assembly import (
    DynamicsWorkspace,
    accumulate_point_inertia,
    eval_site_mass_properties,
    initialize_armature_and_passive_terms,
    match_projection,
)
from ..dense import eval_forward_dynamics, factor_and_solve
from ..kinematics import eval_frame_motion
from ..mechanical_properties import update_cached_params
from ..motion import MotionWorkspace

wp.set_module_options({"enable_backward": False})
_INERTIA_MATRIX = wp.constant(OPERATION_IDS["inertia_matrix"])
_CORIOLIS_FORCE = wp.constant(OPERATION_IDS["coriolis_force"])
_GRAVITY_FORCE = wp.constant(OPERATION_IDS["gravity_force"])
_PASSIVE_FORCE = wp.constant(OPERATION_IDS["passive_force"])
_DYNAMICS_TERMS = wp.constant(OPERATION_IDS["dynamics_terms"])
_STATIC_RESIDUAL = wp.constant(OPERATION_IDS["static_residual"])
_FORWARD_DYNAMICS = wp.constant(OPERATION_IDS["forward_dynamics"])
_INVALID_INPUT = wp.constant(int(StatusCode.INVALID_INPUT))
_SINGULAR = wp.constant(int(StatusCode.SINGULAR))


@wp.kernel
def evaluate_mechanics_kernel(
    first_world: int,
    packed_params: wp.array2d[wp.float64],
    configuration_offset: int,
    num_dofs: int,
    motion_workspace: MotionWorkspace,
    dynamics_workspace: DynamicsWorkspace,
    operation_id: int,
    result: wp.array2d[wp.float64],
    status_codes: wp.array[int],
) -> None:
    """Traverse, assemble and optionally solve one independent system per thread.

    Args:
        first_world: First packed row assigned to this launch.
        packed_params: World rows with physical fields, state and input.
        configuration_offset: First configuration column.
        num_dofs: Generalized velocity width.
        motion_workspace: Shared steps and motion scratch.
        dynamics_workspace: Body sites, coupling and term storage.
        operation_id: Mechanical query identifier.
        result: Packed output rows.
        status_codes: Failure code per world.

    Returns:
        None. Write the requested terms or solve and mask failed worlds.
    """
    world = first_world + wp.tid()
    combined = (
        operation_id == _DYNAMICS_TERMS  # noqa: SIM109 - Warp requires scalar comparisons.
        or operation_id == _FORWARD_DYNAMICS
    )
    reuse = match_projection(
        dynamics_workspace, packed_params, world, configuration_offset, num_dofs
    )
    compute_inertia = (combined or operation_id == _INERTIA_MATRIX) and not reuse
    if dynamics_workspace.inertia_only:
        combined = False
    compute_coriolis = combined or operation_id == _CORIOLIS_FORCE
    static_balance = operation_id == _STATIC_RESIDUAL
    compute_gravity = combined or operation_id == _GRAVITY_FORCE or static_balance
    if static_balance:
        for j in range(num_dofs):
            packed_params[world, configuration_offset + num_dofs + j] = wp.float64(0.0)
    status = int(0)
    if dynamics_workspace.projection_motion_codes.shape[0]:
        valid = dynamics_workspace.projection_motion_codes[world] == 0
    else:
        valid = eval_frame_motion(
            motion_workspace,
            packed_params,
            world,
            configuration_offset,
            num_dofs,
            operation_id != _PASSIVE_FORCE,
            compute_coriolis,
            reuse,
        )
    if (
        not initialize_armature_and_passive_terms(
            dynamics_workspace, packed_params, world, configuration_offset, num_dofs
        )
        or not valid
    ):
        status = _INVALID_INPUT
    for i in range(packed_params.shape[1]):
        if not wp.isfinite(packed_params[world, i]):
            status = _INVALID_INPUT
    gravity = wp.vec3d(
        packed_params[world, 0], packed_params[world, 1], packed_params[world, 2]
    )
    compute_rigid_inertia = update_cached_params(
        dynamics_workspace, packed_params, world
    )
    for i in range(dynamics_workspace.mass_sites.shape[0]):
        if dynamics_workspace.rigid_group_sizes[i] < 0:
            continue
        body = eval_site_mass_properties(
            dynamics_workspace,
            motion_workspace,
            packed_params,
            world,
            configuration_offset,
            num_dofs,
            i,
            compute_rigid_inertia,
        )
        if body.mass < wp.float64(0.0):
            status = _INVALID_INPUT
        if operation_id != _PASSIVE_FORCE:
            accumulate_point_inertia(
                dynamics_workspace,
                motion_workspace,
                world,
                num_dofs,
                motion_workspace.targets[i],
                body,
                gravity,
                compute_inertia,
                compute_coriolis,
                compute_gravity,
            )
    if dynamics_workspace.inertia_only:
        if dynamics_workspace.projected_matrix.shape[0] > 0:
            for i in range(num_dofs * num_dofs):
                dynamics_workspace.projected_matrix[world, i] = (
                    dynamics_workspace.terms[world, i]
                )
        solved = factor_and_solve(
            dynamics_workspace.terms, result, world, num_dofs, False
        )
        if status == 0 and not solved:
            status = _SINGULAR
        status_codes[world] = status
        return
    if operation_id == _FORWARD_DYNAMICS:
        solved = eval_forward_dynamics(
            dynamics_workspace.terms,
            packed_params,
            world,
            num_dofs,
            configuration_offset + 2 * num_dofs,
            result,
        )
        if status == 0 and not solved:
            status = _SINGULAR
    else:
        start = int(0)
        if operation_id == _CORIOLIS_FORCE:
            start = num_dofs * num_dofs
        elif operation_id == _GRAVITY_FORCE or static_balance:
            start = num_dofs * num_dofs + num_dofs
        elif operation_id == _PASSIVE_FORCE:
            start = num_dofs * num_dofs + 2 * num_dofs
        for j in range(result.shape[1]):
            result[world, j] = dynamics_workspace.terms[world, start + j]
            if static_balance:
                result[world, j] += dynamics_workspace.terms[
                    world, start + num_dofs + j
                ]
    for j in range(result.shape[1]):
        if status == 0 and not wp.isfinite(result[world, j]):
            status = _INVALID_INPUT
    status_codes[world] = status
    if status != 0:
        for j in range(result.shape[1]):
            result[world, j] = wp.float64(wp.nan)
