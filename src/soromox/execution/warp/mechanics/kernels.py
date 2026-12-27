# ruff: noqa: UP018
"""Serial systems using the shared double precision Warp SE(3) operators."""

from typing import Any

import warp as wp

from ...mechanics import OPERATIONS
from ...status import StatusCode
from .assembly import Dynamics, accumulate_point_inertia, joint_terms, section_terms
from .dynamics import eval_forward_dynamics, eval_inverse_dynamics
from .kinematics import Path, eval_frame_motion, point_column

wp.set_module_options({"enable_backward": False})
_INERTIA_MATRIX = wp.constant(OPERATIONS.index("inertia_matrix") + 1)
_CORIOLIS_FORCE = wp.constant(OPERATIONS.index("coriolis_force") + 1)
_GRAVITY_FORCE = wp.constant(OPERATIONS.index("gravity_force") + 1)
_PASSIVE_FORCE = wp.constant(OPERATIONS.index("passive_force") + 1)
_FORWARD_DYNAMICS = wp.constant(OPERATIONS.index("forward_dynamics") + 1)
_INVERSE_DYNAMICS = wp.constant(OPERATIONS.index("inverse_dynamics") + 1)
_DYNAMICS_TERMS = wp.constant(OPERATIONS.index("dynamics_terms") + 1)
_INVALID_INPUT = wp.constant(int(StatusCode.INVALID_INPUT))
_SINGULAR = wp.constant(int(StatusCode.SINGULAR))


@wp.kernel
def pack_operands_kernel(
    source: wp.array[Any],
    width: int,
    start: int,
    is_shared: bool,
    world_ids: wp.array[int],
    use_global_ids: bool,
    target: wp.array2d[wp.float64],
) -> None:
    """Copy a physical field into the workspace, broadcasting singleton rows.

    Args:
        source: Contiguous flattened input.
        width: Scalars per source row.
        start: First destination column.
        is_shared: Use source row zero for every world.
        world_ids: Global world IDs of this group.
        use_global_ids: Gather the source by global ID instead of local row.
        target: Packed double precision inputs for this group.

    Returns:
        None. Write the selected field into the target row.
    """
    local_world_id, j = wp.tid()
    source_row = local_world_id
    if use_global_ids:
        source_row = world_ids[local_world_id]
    if is_shared:
        source_row = 0
    target[local_world_id, start + j] = wp.float64(source[source_row * width + j])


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
    path: Path,
    packed_params: wp.array2d[wp.float64],
    offset: int,
    num_dofs: int,
    compute_columns: bool,
    result: wp.array2d[wp.float64],
    status_codes: wp.array[int],
) -> None:
    """Write poses or Jacobians for each requested node.

    Args:
        path: Resolved increments and scratch.
        packed_params: Physical and state inputs.
        offset: Configuration start.
        num_dofs: Active velocity count.
        compute_columns: Request Jacobians.
        result: Flattened native results.
        status_codes: One diagnostic per group row.

    Returns:
        None. Store results and flag invalid worlds.
    """
    world = wp.tid()
    valid = eval_frame_motion(
        path, packed_params, world, offset, num_dofs, compute_columns, False
    )
    for i in range(path.targets.shape[0]):
        node = path.targets[i]
        frame = path.poses[world, node]
        if compute_columns:
            for j in range(num_dofs):
                col = point_column(path.columns[world, node, j], frame.position)
                for k in range(6):
                    result[world, (6 * i + k) * num_dofs + j] = col[k]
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
    packed_params: wp.array2d[wp.float64],
    offset: int,
    num_dofs: int,
    path: Path,
    data: Dynamics,
    operation_id: int,
    result: wp.array2d[wp.float64],
    status_codes: wp.array[int],
) -> None:
    """Traverse, assemble and optionally solve one independent system per thread.

    Args:
        packed_params: World rows with physical fields, state and input.
        offset: First configuration column.
        num_dofs: Generalized velocity width.
        path: Shared steps and motion scratch.
        data: Body sites, coupling and term storage.
        operation_id: Mechanical query identifier.
        result: Packed output rows.
        status_codes: Failure code per world.

    Returns:
        None. Write the requested terms or solve and mask failed worlds.
    """
    world = wp.tid()
    combined = (
        operation_id == _DYNAMICS_TERMS  # noqa: SIM109 - Warp requires scalar comparisons.
        or operation_id == _FORWARD_DYNAMICS
        or operation_id == _INVERSE_DYNAMICS
    )
    compute_inertia = combined or operation_id == _INERTIA_MATRIX
    compute_coriolis = combined or operation_id == _CORIOLIS_FORCE
    compute_gravity = combined or operation_id == _GRAVITY_FORCE
    status = int(0)
    valid = eval_frame_motion(
        path,
        packed_params,
        world,
        offset,
        num_dofs,
        operation_id != _PASSIVE_FORCE,
        compute_coriolis,
    )
    if not joint_terms(data, packed_params, world, offset, num_dofs) or not valid:
        status = _INVALID_INPUT
    for i in range(packed_params.shape[1]):
        if not wp.isfinite(packed_params[world, i]):
            status = _INVALID_INPUT
    gravity = wp.vec3d(
        packed_params[world, 0], packed_params[world, 1], packed_params[world, 2]
    )
    for i in range(data.sites.shape[0]):
        body = section_terms(data, path, packed_params, world, offset, num_dofs, i)
        if body.mass < wp.float64(0.0):
            status = _INVALID_INPUT
        if operation_id != _PASSIVE_FORCE:
            accumulate_point_inertia(
                data,
                path,
                world,
                num_dofs,
                path.targets[i],
                body,
                gravity,
                compute_inertia,
                compute_coriolis,
                compute_gravity,
            )
    if operation_id == _FORWARD_DYNAMICS:
        solved = eval_forward_dynamics(
            data.terms, packed_params, world, num_dofs, offset + 2 * num_dofs, result
        )
        if status == 0 and not solved:
            status = _SINGULAR
    elif operation_id == _INVERSE_DYNAMICS:
        eval_inverse_dynamics(
            data.terms, packed_params, world, num_dofs, offset + 2 * num_dofs, result
        )
    else:
        start = int(0)
        if operation_id == _CORIOLIS_FORCE:
            start = num_dofs * num_dofs
        elif operation_id == _GRAVITY_FORCE:
            start = num_dofs * num_dofs + num_dofs
        elif operation_id == _PASSIVE_FORCE:
            start = num_dofs * num_dofs + 2 * num_dofs
        for j in range(result.shape[1]):
            result[world, j] = data.terms[world, start + j]
    for j in range(result.shape[1]):
        if status == 0 and not wp.isfinite(result[world, j]):
            status = _INVALID_INPUT
    status_codes[world] = status
    if status != 0:
        for j in range(result.shape[1]):
            result[world, j] = wp.float64(wp.nan)
