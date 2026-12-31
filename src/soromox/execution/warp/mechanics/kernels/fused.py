# ruff: noqa: UP018
"""Open trees using the shared double precision Warp SE(3) operators."""

from typing import Any

import warp as wp

from ....status import OPERATION_IDS, StatusCode
from ..assembly import (
    DynamicsWorkspace,
    accumulate_point_inertia,
    eval_site_mass_properties,
    initialize_armature_and_passive_terms,
    match_projection,
    update_cached_params,
)
from ..dense import eval_forward_dynamics, factor_and_solve
from ..kinematics import MotionWorkspace, eval_frame_motion, point_column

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
def pack_operands_kernel(
    world_ids: wp.array[int],
    fields: wp.array[Any],
    q: wp.array2d[Any],
    v: wp.array2d[Any],
    generalized_input: wp.array2d[Any],
    has_input: bool,
    use_global_ids: bool,
    config_start: int,
    dof_indices: wp.array[int],
    num_active_dofs: int,
    target: wp.array2d[wp.float64],
) -> None:
    """Gather all fields and state blocks in one launch per model group.

    Args:
        world_ids: Caller row indices for this group.
        fields: Physical leaf descriptors in traversal order.
        q: Configuration in local world order.
        v: Velocity in local world order.
        generalized_input: Applied forces or prescribed accelerations.
        has_input: Read the supplied input or fill its columns with zeros.
        use_global_ids: Select global rows for a dense input.
        config_start: First column after the physical parameters.
        dof_indices: Model columns for a compact frame query.
        num_active_dofs: Number of velocity columns packed for this query.
        target: Packed double precision workspace.

    Returns:
        None. Writes the packed operands into the workspace.
    """
    local_world_id, block = wp.tid()
    num_fields = fields.shape[0]
    if block < num_fields:
        field = fields[block]
        if field.width == 0:
            return
        source = field.values
        first = (local_world_id * field.width) % source.shape[0]
        for column in range(field.width):
            target[local_world_id, field.start + column] = wp.float64(
                source[first + column]
            )
    elif num_active_dofs < v.shape[1]:
        # Frame queries need only the selected configuration and velocity.
        start = config_start + q.shape[1] - v.shape[1]
        if block == num_fields:
            if start > config_start:
                target[local_world_id, config_start] = wp.float64(q[local_world_id, 0])
            for column in range(num_active_dofs):
                source_col = dof_indices[column] + q.shape[1] - v.shape[1]
                target[local_world_id, start + column] = wp.float64(
                    q[local_world_id, source_col]
                )
        elif block == num_fields + 1:
            for column in range(num_active_dofs):
                target[local_world_id, start + num_active_dofs + column] = wp.float64(
                    v[local_world_id, dof_indices[column]]
                )
    elif block == num_fields:
        for column in range(q.shape[1]):
            target[local_world_id, config_start + column] = wp.float64(
                q[local_world_id, column]
            )
    elif block == num_fields + 1:
        for column in range(v.shape[1]):
            target[local_world_id, config_start + q.shape[1] + column] = wp.float64(
                v[local_world_id, column]
            )
    else:
        row = local_world_id
        if use_global_ids:
            row = world_ids[local_world_id]
        for column in range(v.shape[1]):
            value = wp.float64(0.0)
            if has_input:
                value = wp.float64(
                    generalized_input[row % generalized_input.shape[0], column]
                )
            target[local_world_id, config_start + q.shape[1] + v.shape[1] + column] = (
                value
            )


@wp.kernel
def scatter_status_codes_kernel(
    world_ids: wp.array[int], status_codes: wp.array[int], output: wp.array[int]
) -> None:
    """Restore caller world order after a model batch.

    Args:
        world_ids: Global IDs in group order.
        status_codes: One diagnostic code per group row.
        output: Destination in caller world order.

    Returns:
        None. Write codes to their global world indices.
    """
    local_world_id = wp.tid()
    output[world_ids[local_world_id]] = status_codes[local_world_id]


@wp.kernel
def cast_output_kernel(
    source: wp.array2d[wp.float64], target: wp.array2d[wp.float32]
) -> None:
    """Write a result in the requested single precision storage.

    Args:
        source: Double precision results in group order.
        target: Single precision destination with matching shape.

    Returns:
        None. Store each value in the target precision.
    """
    local_world_id, j = wp.tid()
    target[local_world_id, j] = wp.float32(source[local_world_id, j])


@wp.kernel
def evaluate_frames_kernel(
    first_world: int,
    motion_workspace: MotionWorkspace,
    packed_params: wp.array2d[wp.float64],
    configuration_offset: int,
    num_dofs: int,
    dof_indices: wp.array[int],
    compute_columns: bool,
    result: wp.array2d[wp.float64],
    status_codes: wp.array[int],
) -> None:
    """Write poses or Jacobians for each requested node.

    Args:
        first_world: First packed row assigned to this launch.
        motion_workspace: Resolved increments and scratch.
        packed_params: Physical and state inputs.
        configuration_offset: Configuration start.
        num_dofs: Full model velocity count.
        dof_indices: Destination columns for a compact Jacobian.
        compute_columns: Request Jacobians.
        result: Flattened native results.
        status_codes: One diagnostic per group row.

    Returns:
        None. Store results and flag invalid worlds.
    """
    world = first_world + wp.tid()
    num_active_dofs = motion_workspace.strain_basis.components.shape[0]
    valid = eval_frame_motion(
        motion_workspace,
        packed_params,
        world,
        configuration_offset,
        num_active_dofs,
        compute_columns,
        False,
    )
    if compute_columns and num_active_dofs < num_dofs:
        for j in range(result.shape[1]):
            result[world, j] = wp.float64(0.0)
    for i in range(motion_workspace.targets.shape[0]):
        node = motion_workspace.targets[i]
        frame = motion_workspace.poses[world, node]
        if compute_columns:
            for j in range(num_active_dofs):
                col = point_column(
                    motion_workspace.motion_columns[world, node, j], frame.position
                )
                destination = j
                if num_active_dofs < num_dofs:
                    destination = dof_indices[j]
                for k in range(6):
                    result[world, (6 * i + k) * num_dofs + destination] = col[k]
        else:
            for a in range(4):
                for b in range(4):
                    value = wp.float64(0.0)
                    if a < 3 and b < 3:
                        value = frame.rotation[a, b]
                    elif a < 3:
                        value = frame.position[a]
                    elif b == 3:
                        value = wp.float64(1.0)
                    result[world, 16 * i + 4 * a + b] = value
    for j in range(result.shape[1]):
        if not wp.isfinite(result[world, j]):
            valid = False
    status_codes[world] = wp.where(valid, 0, _INVALID_INPUT)
    if not valid:
        for j in range(result.shape[1]):
            result[world, j] = wp.float64(wp.nan)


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
