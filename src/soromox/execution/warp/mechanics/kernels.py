# ruff: noqa: UP018
"""Small fixed base systems using the shared double precision Warp SE(3) operators."""

from typing import Any

import warp as wp

from ...mechanics import OPERATIONS, layout
from ...status import StatusCode
from ..math.spatial import Vec6d
from ._reference import eval_frame_motion, frame_jacobian
from .assembly import (
    RodSection,
    Terms,
    accumulate_point_inertia,
    joint_terms,
    rod_section,
    site_inertia,
)
from .dynamics import eval_forward_dynamics, eval_inverse_dynamics
from .kinematics import Path, point_column
from .kinematics import eval_frame_motion as eval_serial

wp.set_module_options({"enable_backward": False})
_FORWARD_KINEMATICS = wp.constant(OPERATIONS.index("forward_kinematics") + 1)
_JACOBIAN = wp.constant(OPERATIONS.index("jacobian") + 1)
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
def evaluate_mechanics_kernel(
    packed_params: wp.array2d[wp.float64],
    offset: int,
    num_dofs: int,
    strain_indices: wp.array[int],
    second_joint_position: wp.vec3d,
    sites: wp.array3d[wp.float64],
    joint_coupling: wp.array2d[wp.float64],
    operation_id: int,
    result: wp.array2d[wp.float64],
    status_codes: wp.array[int],
) -> None:
    """Assemble one independent system per thread using resolved physical sites.

    Args:
        packed_params: Packed rows from mechanics.fields, followed by q, v and load or acceleration.
        offset: Index of the first configuration column.
        num_dofs: Active velocity dimension, at most six.
        strain_indices: Strain component indices, empty for a rigid serial chain.
        second_joint_position: Position of the second joint in the parent link frame, in meters.
        sites: Frame depth, coordinate, fraction flag, translation, rotation,
            body data offset and quadrature weight for every sample.
        joint_coupling: Joint preload, stiffness and damping matrices in row order.
        operation_id: Mechanical operation ID shared by both backends.
        result: Flattened output for each world in this group.
        status_codes: Group failure codes for the current operation.

    Returns:
        None. Each thread writes one result row and status code. The combined row
        contains the flattened inertia matrix, then Cv, G and P in order.

    """
    local_world_id = wp.tid()
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    is_rod = strain_indices.shape[0] > 0
    is_dynamics = operation_id != _FORWARD_KINEMATICS and operation_id != _JACOBIAN
    return_all_terms = operation_id == _DYNAMICS_TERMS
    is_inverse = operation_id == _INVERSE_DYNAMICS
    compute_all_terms = (
        return_all_terms or is_inverse or operation_id == _FORWARD_DYNAMICS
    )
    compute_inertia = compute_all_terms or operation_id == _INERTIA_MATRIX
    compute_coriolis = compute_all_terms or operation_id == _CORIOLIS_FORCE
    compute_gravity = compute_all_terms or operation_id == _GRAVITY_FORCE
    compute_passive = compute_all_terms or operation_id == _PASSIVE_FORCE
    failed = int(0)
    q = Vec6d()
    v = Vec6d()
    generalized_input = Vec6d()
    xi = Vec6d()
    xi_dot = Vec6d()
    terms = Terms()
    section = RodSection()
    gravity = wp.vec3d(
        packed_params[local_world_id, 0],
        packed_params[local_world_id, 1],
        packed_params[local_world_id, 2],
    )
    for j in range(num_dofs):
        q[j] = packed_params[local_world_id, offset + j]
        v[j] = packed_params[local_world_id, offset + num_dofs + j]
        generalized_input[j] = packed_params[local_world_id, offset + 2 * num_dofs + j]
        if not wp.isfinite(q[j]):
            failed = _INVALID_INPUT
    if is_dynamics:
        for j in range(packed_params.shape[1]):
            if not wp.isfinite(packed_params[local_world_id, j]):
                failed = _INVALID_INPUT
    if is_rod:
        L = packed_params[local_world_id, layout.LENGTH]
        if zero >= L:
            failed = _INVALID_INPUT
        for k in range(6):
            xi[k] = packed_params[local_world_id, layout.REFERENCE_STRAIN + k]
        delta_xi = Vec6d()
        for j in range(num_dofs):
            k = strain_indices[j]
            xi[k] += q[j]
            xi_dot[k] = v[j]
            delta_xi[k] = q[j]
        if is_dynamics:
            section = rod_section(
                packed_params, local_world_id, strain_indices, delta_xi, compute_passive
            )
            terms.passive_force = section.passive
            if section.code != 0:
                failed = section.code
    elif is_dynamics:
        terms, code = joint_terms(
            packed_params, local_world_id, q, v, joint_coupling, compute_passive
        )
        if code != 0:
            failed = code
    for site_index in range(sites.shape[1]):
        s = sites[local_world_id, site_index, 1]
        if is_rod and sites[local_world_id, site_index, 2] > zero:
            s *= packed_params[local_world_id, layout.LENGTH]
        if is_rod and (s < zero or s > packed_params[local_world_id, layout.LENGTH]):
            failed = _INVALID_INPUT
        if operation_id == _PASSIVE_FORCE:
            continue
        m = eval_frame_motion(
            packed_params,
            local_world_id,
            q,
            v,
            xi,
            xi_dot,
            strain_indices,
            second_joint_position,
            sites,
            site_index,
            s,
        )
        rotation = m.rotation
        position = m.origin
        mass = wp.float64(0.0)
        inertia_com = wp.mat33d()
        if is_dynamics:
            mass, inertia_com, position = site_inertia(
                packed_params,
                local_world_id,
                int(sites[local_world_id, site_index, 15]),
                sites[local_world_id, site_index, 16],
                section,
                rotation,
                position,
            )
            if mass < zero:
                failed = _INVALID_INPUT
        if operation_id == _FORWARD_KINEMATICS:
            for a in range(4):
                for b in range(4):
                    val = wp.float64(0.0)
                    if a < 3 and b < 3:
                        val = rotation[a, b]
                    elif a < 3:
                        val = position[a]
                    elif b == 3:
                        val = one
                    result[local_world_id, 16 * site_index + 4 * a + b] = val
        else:
            J = frame_jacobian(m.columns, position, num_dofs)
            if operation_id == _JACOBIAN:
                for j in range(num_dofs):
                    for k in range(6):
                        result[local_world_id, (6 * site_index + k) * num_dofs + j] = J[
                            k, j
                        ]
            else:
                terms = accumulate_point_inertia(
                    terms,
                    num_dofs,
                    J,
                    m.convective_acceleration,
                    position,
                    rotation,
                    mass,
                    inertia_com,
                    v,
                    gravity,
                    compute_inertia,
                    compute_coriolis,
                    compute_gravity,
                )
    if operation_id == _INERTIA_MATRIX or return_all_terms:
        for a in range(num_dofs):
            for b in range(num_dofs):
                result[local_world_id, num_dofs * a + b] = terms.inertia_matrix[a, b]
            if return_all_terms:
                result[local_world_id, num_dofs * num_dofs + a] = terms.coriolis_force[
                    a
                ]
                result[local_world_id, num_dofs * num_dofs + num_dofs + a] = (
                    terms.gravity_force[a]
                )
                result[local_world_id, num_dofs * num_dofs + 2 * num_dofs + a] = (
                    terms.passive_force[a]
                )
    elif is_dynamics:
        load = terms.coriolis_force
        if operation_id == _GRAVITY_FORCE:
            load = terms.gravity_force
        elif operation_id == _PASSIVE_FORCE:
            load = terms.passive_force
        elif is_inverse:
            load = eval_inverse_dynamics(terms, generalized_input)
        elif operation_id == _FORWARD_DYNAMICS:
            load = eval_forward_dynamics(terms, generalized_input, num_dofs)
            if failed == 0 and not wp.isfinite(load[0]):
                failed = _SINGULAR
        for j in range(num_dofs):
            result[local_world_id, j] = load[j]
    for j in range(result.shape[1]):
        if failed == 0 and not wp.isfinite(result[local_world_id, j]):
            failed = _INVALID_INPUT
    status_codes[local_world_id] = failed
    if failed != 0:
        for j in range(result.shape[1]):
            result[local_world_id, j] = wp.float64(wp.nan)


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
    valid = eval_serial(path, packed_params, world, offset, num_dofs, compute_columns)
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
