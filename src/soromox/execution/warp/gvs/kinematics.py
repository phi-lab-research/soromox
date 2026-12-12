# ruff: noqa: I001, SIM109, UP018
"""Fused, runtime-shaped GVS pose and inertial-Jacobian Warp kernels."""

from __future__ import annotations

import warp as wp

from .strain_parameterization import (
    _basis_slot_value,
    GVSStrainData,
    strain_value,
    strain_column,
)

from soromox.execution.warp.common.se3 import (
    Vec6d,
    _ad_action,
    _adjoint_inverse_action,
    _exponential_transform,
    _forward_coefficients,
    _left_action,
    _left_coefficients,
    _translation,
)

wp.set_module_options({"enable_backward": False})


SPATIAL_DIM = 6
BASIS_FAMILY_MONOMIAL = wp.constant(0)
BASIS_FAMILY_LEGENDRE = wp.constant(1)
BASIS_FAMILY_CHEBYSHEV = wp.constant(2)
BASIS_FAMILY_FOURIER = wp.constant(3)
BASIS_FAMILY_GAUSSIAN = wp.constant(4)
BASIS_FAMILY_IMQ = wp.constant(5)


@wp.func
def _relative_pose_from_inverse_adjoint(
    adjoint: wp.array2d[wp.float64], base_row: int
) -> wp.mat44d:
    """Reconstruct one relative SE(3) pose from its inverse adjoint.

    Args:
        adjoint: Flattened inverse-adjoint matrix storage.
        base_row: First row of the selected six-by-six operator.

    Returns:
        Relative homogeneous transform represented by the operator.
    """

    result = wp.mat44d()
    for row in range(3):
        for column in range(3):
            result[row, column] = adjoint[base_row + column, row]
    p_hat = wp.mat33d()
    for row in range(3):
        for column in range(3):
            value = wp.float64(0.0)
            for k in range(3):
                value -= result[row, k] * adjoint[base_row + 3 + k, column]
            p_hat[row, column] = value
    result[0, 3] = p_hat[2, 1]
    result[1, 3] = p_hat[0, 2]
    result[2, 3] = p_hat[1, 0]
    result[3, 3] = wp.float64(1.0)
    return result


@wp.func
def _load_node_pose(node_pose: wp.array2d[wp.float64], node_item: int) -> wp.mat44d:
    """Load one homogeneous transform from flattened node storage.

    Args:
        node_pose: Flattened node-pose workspace.
        node_item: Selected node index.

    Returns:
        Four-by-four homogeneous transform at the node.
    """

    result = wp.mat44d()
    for row in range(4):
        for column in range(4):
            result[row, column] = node_pose[node_item * 4 + row, column]
    return result


@wp.func
def _store_node_pose(
    node_pose: wp.array2d[wp.float64], node_item: int, value: wp.mat44d
):
    """Store one homogeneous transform in flattened node storage.

    Args:
        node_pose: Flattened node-pose workspace.
        node_item: Destination node index.
        value: Four-by-four homogeneous transform to store.

    Returns:
        None. ``node_pose`` is updated in place.
    """

    for row in range(4):
        for column in range(4):
            node_pose[node_item * 4 + row, column] = value[row, column]


@wp.func
def _basis_width(
    basis_family: int,
    active_params: wp.array2d[wp.float64],
    order_params: wp.array2d[wp.float64],
    segment: int,
    row: int,
) -> int:
    """Return the padded coordinate width of one strain row.

    Args:
        basis_family: Integer basis-family identifier.
        active_params: Per-segment row activation parameters.
        order_params: Per-segment row basis orders.
        segment: Selected segment index.
        row: Selected spatial strain row.

    Returns:
        Number of local basis columns occupied by the row.
    """

    active = int(active_params[segment, row])
    order = int(order_params[segment, row])
    if basis_family == BASIS_FAMILY_FOURIER:
        return active * (2 * order + 1)
    return active * (order + 1)


@wp.func
def _basis_column_value(
    basis_type_index: wp.array[wp.int32],
    active_params: wp.array2d[wp.float64],
    order_params: wp.array2d[wp.float64],
    basis_rows: wp.array2d[wp.int32],
    segment_lengths: wp.array[wp.float64],
    scale_rotations: int,
    segment: int,
    column: int,
    x: wp.float64,
) -> wp.float64:
    """Evaluate one padded GVS link-basis column.

    Args:
        basis_type_index: Basis-family identifier for every segment.
        active_params: Per-segment row activation parameters.
        order_params: Per-segment row basis orders.
        basis_rows: Spatial row occupied by each local column.
        segment_lengths: Physical link lengths.
        scale_rotations: Whether angular rows are divided by link length.
        segment: Selected segment index.
        column: Selected padded local basis column.
        x: Normalized segment coordinate.

    Returns:
        Scalar value of the requested sparse basis column.
    """

    row = basis_rows[segment, column]
    if row < 0:
        return wp.float64(0.0)
    basis_family = basis_type_index[segment]
    offset = int(0)
    previous_row = int(0)
    while previous_row < row:
        offset += _basis_width(
            basis_family, active_params, order_params, segment, previous_row
        )
        previous_row += 1
    slot = column - offset
    value = _basis_slot_value(basis_family, x, int(order_params[segment, row]), slot)
    if scale_rotations != 0 and row < 3:
        value /= segment_lengths[segment]
    return value


@wp.func
def gvs_node_poses_at(
    environment: int,
    joint_adjoint: wp.array2d[wp.float64],
    cell_adjoint: wp.array2d[wp.float64],
    base_transform: wp.array2d[wp.float64],
    segment_lengths: wp.array[wp.float64],
    num_cells_array: wp.array[wp.int32],
    node_pose: wp.array2d[wp.float64],
):
    """Build GVS cell-boundary poses without Jacobian propagation.

    Explicit indices address the supplied array views. Homogeneous wrappers pass the
    full batch; packed wrappers pass one world's views and local indices.

    Args:
        environment: Batch row in the supplied arrays; use zero for a single-world view.
        joint_adjoint: Flattened inverse adjoints for every joint.
        cell_adjoint: Flattened inverse adjoints for every full link cell.
        base_transform: Absolute robot base transform.
        segment_lengths: Physical link lengths used for the segment count.
        num_cells_array: One-entry array containing the padded cell count.
        node_pose: Caller-owned flattened node-pose workspace.

    Returns:
        None. Cell-boundary poses are written in place.
    """
    num_segments = segment_lengths.shape[0]
    num_cells = num_cells_array[0]
    current_pose = wp.mat44d()
    row = int(0)
    while row < 4:
        column = int(0)
        while column < 4:
            current_pose[row, column] = base_transform[row, column]
            column += 1
        row += 1
    segment = int(0)
    while segment < num_segments:
        joint_base = (environment * num_segments + segment) * SPATIAL_DIM
        current_pose = current_pose * _relative_pose_from_inverse_adjoint(
            joint_adjoint, joint_base
        )
        node_item = (environment * num_segments + segment) * (num_cells + 1)
        _store_node_pose(node_pose, node_item, current_pose)
        cell = int(0)
        while cell < num_cells:
            cell_base = (
                (environment * num_segments + segment) * num_cells + cell
            ) * SPATIAL_DIM
            current_pose = current_pose * _relative_pose_from_inverse_adjoint(
                cell_adjoint, cell_base
            )
            _store_node_pose(node_pose, node_item + cell + 1, current_pose)
            cell += 1
        segment += 1


@wp.struct
class GVSNodePosesData:
    """Buffers for GVS node poses.

    Array fields are non-owning views; the caller must retain their allocations
    for every launch and captured graph. Homogeneous kernels receive this struct
    directly with batched fields spanning E worlds and shared structural fields.
    Packed kernels select it from a device array with E = 1 per descriptor; each
    descriptor may have its own structural dimensions and parameter values.

    Attributes:
        joint_adjoint: Flattened inverse adjoints for every joint.
        cell_adjoint: Flattened inverse adjoints for every full link cell.
        base_transform: Absolute robot base transform.
        segment_lengths: Physical link lengths used for the segment count.
        num_cells_array: One-entry array containing the padded cell count.
        node_pose: Caller-owned flattened node-pose workspace.
    """

    joint_adjoint: wp.array2d[wp.float64]
    cell_adjoint: wp.array2d[wp.float64]
    base_transform: wp.array2d[wp.float64]
    segment_lengths: wp.array[wp.float64]
    num_cells_array: wp.array[wp.int32]
    node_pose: wp.array2d[wp.float64]


@wp.kernel(enable_backward=False)
def homogeneous_gvs_node_poses_kernel(data: GVSNodePosesData):
    """Propagate boundary poses for a homogeneous batch.

    All worlds use the same structural dimensions and coordinate layout. Dimensions:
    E = worlds.

    Shared across worlds: ``base_transform``, ``segment_lengths``,
    ``num_cells_array``.

    State, computed operator, workspace and output arrays carry the world axis,
    either explicitly or flattened as documented by the struct. Values may differ by
    world.

    Launch with ``dim=E``: one thread traverses each world.

    Args:
        data: Shared GVSNodePosesData layout referencing the complete homogeneous
            batch (E worlds). See the struct for field shapes and ownership.

    Returns:
        None. Cell-boundary poses are written in place.
    """
    environment = wp.tid()
    gvs_node_poses_at(
        environment,
        data.joint_adjoint,
        data.cell_adjoint,
        data.base_transform,
        data.segment_lengths,
        data.num_cells_array,
        data.node_pose,
    )


@wp.kernel(enable_backward=False)
def packed_gvs_node_poses_kernel(
    world_data: wp.array[GVSNodePosesData], work_items: wp.array[wp.vec3i]
):
    """Build GVS cell-boundary poses without Jacobian propagation using packed world data.

    Each selected descriptor contains one world (E = 1). Structure and numerical
    model parameters may differ between worlds. Descriptors may share allocations
    when their values match.

    Launch with ``dim=len(work_items)``; each thread handles one work item.

    Args:
        world_data: Device array of per-world data views, including caller-owned
            outputs and workspaces. Keep every referenced allocation alive.
        work_items: INT32 triples ``(world_index, local_index, 0)``. The local
            index is zero (one work item per world). The third component is reserved.

    Returns:
        None. Cell-boundary poses are written in place.
    """
    item = wp.tid()
    entry = work_items[item]
    data = world_data[entry[0]]
    gvs_node_poses_at(
        0,
        data.joint_adjoint,
        data.cell_adjoint,
        data.base_transform,
        data.segment_lengths,
        data.num_cells_array,
        data.node_pose,
    )


@wp.func
def gvs_node_states_at(
    environment: int,
    joint_adjoint: wp.array2d[wp.float64],
    joint_tangent: wp.array2d[wp.float64],
    cell_adjoint: wp.array2d[wp.float64],
    cell_tangent_local: wp.array2d[wp.float64],
    link_global_to_local: wp.array2d[wp.int32],
    base_transform: wp.array2d[wp.float64],
    num_cells_array: wp.array[wp.int32],
    node_pose: wp.array2d[wp.float64],
    node_jacobian: wp.array2d[wp.float64],
):
    """Build reusable GVS cell-boundary pose and body-Jacobian states.

    Explicit indices address the supplied array views. Homogeneous wrappers pass the
    full batch; packed wrappers pass one world's views and local indices.

    Args:
        environment: Batch row in the supplied arrays; use zero for a single-world view.
        joint_adjoint: Flattened inverse adjoints for every joint.
        joint_tangent: Joint tangents in active coordinates.
        cell_adjoint: Flattened inverse adjoints for every full link cell.
        cell_tangent_local: Full-cell tangents in padded local coordinates.
        link_global_to_local: Active-to-local link-coordinate map.
        base_transform: Absolute robot base transform.
        num_cells_array: One-entry array containing the padded cell count.
        node_pose: Caller-owned flattened node-pose workspace.
        node_jacobian: Caller-owned flattened body-Jacobian workspace.

    Returns:
        None. Boundary states are written in place.
    """
    num_dofs = link_global_to_local.shape[1]
    num_segments = link_global_to_local.shape[0]
    num_cells = num_cells_array[0]
    current_pose = wp.mat44d()
    row = int(0)
    while row < 4:
        column = int(0)
        while column < 4:
            current_pose[row, column] = base_transform[row, column]
            column += 1
        row += 1
    segment = int(0)
    while segment < num_segments:
        joint_base = (environment * num_segments + segment) * SPATIAL_DIM
        relative = _relative_pose_from_inverse_adjoint(joint_adjoint, joint_base)
        current_pose = current_pose * relative
        node_item = (environment * num_segments + segment) * (num_cells + 1)
        _store_node_pose(node_pose, node_item, current_pose)
        row = int(0)
        while row < SPATIAL_DIM:
            column = int(0)
            while column < num_dofs:
                value = wp.float64(0.0)
                k = int(0)
                while k < SPATIAL_DIM:
                    previous = wp.float64(0.0)
                    if segment > 0:
                        previous = node_jacobian[
                            (
                                (environment * num_segments + segment - 1)
                                * (num_cells + 1)
                                + num_cells
                            )
                            * SPATIAL_DIM
                            + k,
                            column,
                        ]
                    value += joint_adjoint[joint_base + row, k] * (
                        previous + joint_tangent[joint_base + k, column]
                    )
                    k += 1
                node_jacobian[node_item * SPATIAL_DIM + row, column] = value
                column += 1
            row += 1
        cell = int(0)
        while cell < num_cells:
            cell_base = (
                (environment * num_segments + segment) * num_cells + cell
            ) * SPATIAL_DIM
            relative = _relative_pose_from_inverse_adjoint(cell_adjoint, cell_base)
            current_pose = current_pose * relative
            previous_item = node_item + cell
            next_item = previous_item + 1
            _store_node_pose(node_pose, next_item, current_pose)
            row = int(0)
            while row < SPATIAL_DIM:
                column = int(0)
                while column < num_dofs:
                    local = link_global_to_local[segment, column]
                    value = wp.float64(0.0)
                    k = int(0)
                    while k < SPATIAL_DIM:
                        tangent = wp.float64(0.0)
                        if local >= 0:
                            tangent = cell_tangent_local[cell_base + k, local]
                        value += cell_adjoint[cell_base + row, k] * (
                            node_jacobian[previous_item * SPATIAL_DIM + k, column]
                            + tangent
                        )
                        k += 1
                    node_jacobian[next_item * SPATIAL_DIM + row, column] = value
                    column += 1
                row += 1
            cell += 1
        segment += 1


@wp.struct
class GVSNodeStatesData:
    """Buffers for GVS node states.

    Array fields are non-owning views; the caller must retain their allocations
    for every launch and captured graph. Homogeneous kernels receive this struct
    directly with batched fields spanning E worlds and shared structural fields.
    Packed kernels select it from a device array with E = 1 per descriptor; each
    descriptor may have its own structural dimensions and parameter values.

    Attributes:
        joint_adjoint: Flattened inverse adjoints for every joint.
        joint_tangent: Joint tangents in active coordinates.
        cell_adjoint: Flattened inverse adjoints for every full link cell.
        cell_tangent_local: Full-cell tangents in padded local coordinates.
        link_global_to_local: Active-to-local link-coordinate map.
        base_transform: Absolute robot base transform.
        num_cells_array: One-entry array containing the padded cell count.
        node_pose: Caller-owned flattened node-pose workspace.
        node_jacobian: Caller-owned flattened body-Jacobian workspace.
    """

    joint_adjoint: wp.array2d[wp.float64]
    joint_tangent: wp.array2d[wp.float64]
    cell_adjoint: wp.array2d[wp.float64]
    cell_tangent_local: wp.array2d[wp.float64]
    link_global_to_local: wp.array2d[wp.int32]
    base_transform: wp.array2d[wp.float64]
    num_cells_array: wp.array[wp.int32]
    node_pose: wp.array2d[wp.float64]
    node_jacobian: wp.array2d[wp.float64]


@wp.kernel(enable_backward=False)
def homogeneous_gvs_node_states_kernel(data: GVSNodeStatesData):
    """Propagate boundary poses and Jacobians for a homogeneous batch.

    All worlds use the same structural dimensions and coordinate layout. Dimensions:
    E = worlds.

    Shared across worlds: ``link_global_to_local``, ``base_transform``,
    ``num_cells_array``.

    State, computed operator, workspace and output arrays carry the world axis,
    either explicitly or flattened as documented by the struct. Values may differ by
    world.

    Launch with ``dim=E``: one thread traverses each world.

    Args:
        data: Shared GVSNodeStatesData layout referencing the complete homogeneous
            batch (E worlds). See the struct for field shapes and ownership.

    Returns:
        None. Boundary states are written in place.
    """
    environment = wp.tid()
    gvs_node_states_at(
        environment,
        data.joint_adjoint,
        data.joint_tangent,
        data.cell_adjoint,
        data.cell_tangent_local,
        data.link_global_to_local,
        data.base_transform,
        data.num_cells_array,
        data.node_pose,
        data.node_jacobian,
    )


@wp.kernel(enable_backward=False)
def packed_gvs_node_states_kernel(
    world_data: wp.array[GVSNodeStatesData], work_items: wp.array[wp.vec3i]
):
    """Build reusable GVS cell-boundary pose and body-Jacobian states using packed world data.

    Each selected descriptor contains one world (E = 1). Structure and numerical
    model parameters may differ between worlds. Descriptors may share allocations
    when their values match.

    Launch with ``dim=len(work_items)``; each thread handles one work item.

    Args:
        world_data: Device array of per-world data views, including caller-owned
            outputs and workspaces. Keep every referenced allocation alive.
        work_items: INT32 triples ``(world_index, local_index, 0)``. The local
            index is zero (one work item per world). The third component is reserved.

    Returns:
        None. Boundary states are written in place.
    """
    item = wp.tid()
    entry = work_items[item]
    data = world_data[entry[0]]
    gvs_node_states_at(
        0,
        data.joint_adjoint,
        data.joint_tangent,
        data.cell_adjoint,
        data.cell_tangent_local,
        data.link_global_to_local,
        data.base_transform,
        data.num_cells_array,
        data.node_pose,
        data.node_jacobian,
    )


@wp.func
def gvs_cooperative_node_states_at(
    environment: int,
    lane: int,
    joint_adjoint: wp.array2d[wp.float64],
    joint_tangent: wp.array2d[wp.float64],
    cell_adjoint: wp.array2d[wp.float64],
    cell_tangent_local: wp.array2d[wp.float64],
    link_global_to_local: wp.array2d[wp.int32],
    base_transform: wp.array2d[wp.float64],
    num_cells_array: wp.array[wp.int32],
    node_pose: wp.array2d[wp.float64],
    node_jacobian: wp.array2d[wp.float64],
):
    """Build GVS boundary states cooperatively on CUDA.

    Explicit indices address the supplied array views. Homogeneous wrappers pass the
    full batch; packed wrappers pass one world's views and local indices.

    One persistent block owns an environment. Joint and cell traversal remains
    serial, while the six-by-DOF Jacobian propagation is distributed across
    lanes. This is the CUDA schedule for the same recurrence implemented by
    :func:`homogeneous_gvs_node_states_kernel`.

    Args:
        environment: Batch row in the supplied arrays; use zero for a single-world view.
        lane: Thread index within the cooperative work item.
        joint_adjoint: Flattened inverse adjoints for every joint.
        joint_tangent: Joint tangents in active coordinates.
        cell_adjoint: Flattened inverse adjoints for every full link cell.
        cell_tangent_local: Full-cell tangents in padded local coordinates.
        link_global_to_local: Active-to-local link-coordinate map.
        base_transform: Absolute robot base transform.
        num_cells_array: One-entry array containing the padded cell count.
        node_pose: Caller-owned flattened node-pose workspace.
        node_jacobian: Caller-owned flattened body-Jacobian workspace.

    Returns:
        None. Boundary states are written in place.
    """
    num_dofs = link_global_to_local.shape[1]
    num_segments = link_global_to_local.shape[0]
    num_cells = num_cells_array[0]
    barrier = wp.tile_zeros(shape=(1,), dtype=wp.int32, storage="shared")
    current_pose = wp.mat44d()
    if lane == 0:
        row = int(0)
        while row < 4:
            column = int(0)
            while column < 4:
                current_pose[row, column] = base_transform[row, column]
                column += 1
            row += 1
    wp.tile_scatter_masked(barrier, 0, int(0), lane == 0)
    segment = int(0)
    while segment < num_segments:
        joint_base = (environment * num_segments + segment) * SPATIAL_DIM
        node_item = (environment * num_segments + segment) * (num_cells + 1)
        if lane == 0:
            current_pose = current_pose * _relative_pose_from_inverse_adjoint(
                joint_adjoint, joint_base
            )
            _store_node_pose(node_pose, node_item, current_pose)
        entry = lane
        while entry < SPATIAL_DIM * num_dofs:
            row = entry // num_dofs
            column = entry - row * num_dofs
            value = wp.float64(0.0)
            k = int(0)
            while k < SPATIAL_DIM:
                previous = wp.float64(0.0)
                if segment > 0:
                    previous = node_jacobian[
                        (
                            (environment * num_segments + segment - 1) * (num_cells + 1)
                            + num_cells
                        )
                        * SPATIAL_DIM
                        + k,
                        column,
                    ]
                value += joint_adjoint[joint_base + row, k] * (
                    previous + joint_tangent[joint_base + k, column]
                )
                k += 1
            node_jacobian[node_item * SPATIAL_DIM + row, column] = value
            entry += wp.block_dim()
        wp.tile_scatter_masked(barrier, 0, int(0), lane == 0)
        cell = int(0)
        while cell < num_cells:
            cell_base = (
                (environment * num_segments + segment) * num_cells + cell
            ) * SPATIAL_DIM
            previous_item = node_item + cell
            next_item = previous_item + 1
            if lane == 0:
                current_pose = current_pose * _relative_pose_from_inverse_adjoint(
                    cell_adjoint, cell_base
                )
                _store_node_pose(node_pose, next_item, current_pose)
            entry = lane
            while entry < SPATIAL_DIM * num_dofs:
                row = entry // num_dofs
                column = entry - row * num_dofs
                local = link_global_to_local[segment, column]
                value = wp.float64(0.0)
                k = int(0)
                while k < SPATIAL_DIM:
                    tangent = wp.float64(0.0)
                    if local >= 0:
                        tangent = cell_tangent_local[cell_base + k, local]
                    value += cell_adjoint[cell_base + row, k] * (
                        node_jacobian[previous_item * SPATIAL_DIM + k, column] + tangent
                    )
                    k += 1
                node_jacobian[next_item * SPATIAL_DIM + row, column] = value
                entry += wp.block_dim()
            wp.tile_scatter_masked(barrier, 0, int(0), lane == 0)
            cell += 1
        segment += 1


@wp.kernel(enable_backward=False)
def homogeneous_gvs_cooperative_node_states_kernel(data: GVSNodeStatesData):
    """Propagate homogeneous boundary poses and Jacobians cooperatively.

    All worlds use the same structural dimensions and coordinate layout. Dimensions:
    E = worlds, B = threads per block.

    Shared across worlds: ``link_global_to_local``, ``base_transform``,
    ``num_cells_array``.

    State, computed operator, workspace and output arrays carry the world axis,
    either explicitly or flattened as documented by the struct. Values may differ by
    world.

    Launch with ``wp.launch_tiled(..., dim=E, block_dim=B)`` with at least 32 CUDA
    threads per block; all lanes cooperate on one world.

    One persistent block owns an environment. Joint and cell traversal remains
    serial, while the six-by-DOF Jacobian propagation is distributed across
    lanes. This is the CUDA schedule for the same recurrence implemented by
    :func:`homogeneous_gvs_node_states_kernel`.

    Args:
        data: Shared GVSNodeStatesData layout referencing the complete homogeneous
            batch (E worlds). See the struct for field shapes and ownership.

    Returns:
        None. Boundary states are written in place.
    """
    environment, lane = wp.tid()
    gvs_cooperative_node_states_at(
        environment,
        lane,
        data.joint_adjoint,
        data.joint_tangent,
        data.cell_adjoint,
        data.cell_tangent_local,
        data.link_global_to_local,
        data.base_transform,
        data.num_cells_array,
        data.node_pose,
        data.node_jacobian,
    )


@wp.kernel(enable_backward=False)
def packed_gvs_cooperative_node_states_kernel(
    world_data: wp.array[GVSNodeStatesData],
    work_items: wp.array[wp.vec3i],
):
    """Build GVS boundary states cooperatively on CUDA using packed world data.

    Each selected descriptor contains one world (E = 1). Structure and numerical
    model parameters may differ between worlds. Descriptors may share allocations
    when their values match.

    Launch with ``wp.launch_tiled(..., dim=len(work_items), block_dim=B)``.
    Each block cooperates on one work item; all lanes must participate.
    Use at least 32 threads per CUDA block.

    Args:
        world_data: Device array of per-world data views, including caller-owned
            outputs and workspaces. Keep every referenced allocation alive.
        work_items: INT32 triples ``(world_index, local_index, 0)``. The local
            index is zero (one work item per world). The third component is reserved.

    Returns:
        None. Boundary states are written in place.
    """
    item, lane = wp.tid()
    entry = work_items[item]
    data = world_data[entry[0]]
    gvs_cooperative_node_states_at(
        0,
        lane,
        data.joint_adjoint,
        data.joint_tangent,
        data.cell_adjoint,
        data.cell_tangent_local,
        data.link_global_to_local,
        data.base_transform,
        data.num_cells_array,
        data.node_pose,
        data.node_jacobian,
    )


@wp.func
def gvs_pose_samples_at(
    strain: GVSStrainData,
    environment: int,
    sample: int,
    q: wp.array2d[wp.float64],
    s: wp.array2d[wp.float64],
    link_local_to_global: wp.array2d[wp.int32],
    link_basis_rows: wp.array2d[wp.int32],
    link_reference_z1: wp.array2d[wp.float64],
    link_reference_z2: wp.array2d[wp.float64],
    segment_lengths: wp.array[wp.float64],
    segment_starts: wp.array[wp.float64],
    integration_points: wp.array2d[wp.float64],
    basis_type_index: wp.array[wp.int32],
    basis_active_params: wp.array2d[wp.float64],
    basis_order_params: wp.array2d[wp.float64],
    magnus_points: wp.array[wp.float64],
    scale_rotations_array: wp.array[wp.int32],
    epsilons: wp.array[wp.float64],
    num_cells_array: wp.array[wp.int32],
    node_pose: wp.array2d[wp.float64],
    poses: wp.array4d[wp.float64],
):
    """Evaluate GVS poses without Jacobian recurrence or output work.

    Explicit indices address the supplied array views. Homogeneous wrappers pass the
    full batch; packed wrappers pass one world's views and local indices.

    Args:
        strain: Native strain descriptor used to evaluate configuration-dependent samples.
        environment: Batch row in the supplied arrays; use zero for a single-world view.
        sample: Sample index within the selected environment.
        q: Batched active configurations ``(E, D)``.
        s: Per-environment abscissae with shape ``(E, N)``.
        link_local_to_global: Padded local-to-active link-coordinate map.
        link_basis_rows: Spatial row occupied by every local basis column.
        link_reference_z1: Reference strain at first Magnus nodes.
        link_reference_z2: Reference strain at second Magnus nodes.
        segment_lengths: Physical link lengths.
        segment_starts: Cumulative link-start positions.
        integration_points: Normalized cell-boundary coordinates.
        basis_type_index: Basis-family index for every segment.
        basis_active_params: Per-row basis activation parameters.
        basis_order_params: Per-row basis-order parameters.
        magnus_points: Two normalized Gauss points within a partial cell.
        scale_rotations_array: One-entry rotational-basis scaling flag.
        epsilons: Exponential and tangent thresholds.
        num_cells_array: One-entry array containing the padded cell count.
        node_pose: Precomputed flattened node poses.
        poses: Caller-owned SE(3) pose output.

    Returns:
        None. Pose outputs are written in place.
    """
    num_segments = segment_lengths.shape[0]
    num_cells = num_cells_array[0]
    abscissa = s[environment, sample]
    segment = int(0)
    i = int(0)
    while i < num_segments + 1:
        if abscissa > segment_starts[i]:
            segment = i
        i += 1
    segment = wp.max(0, wp.min(segment, num_segments - 1))
    length = segment_lengths[segment]
    x = wp.float64(0.0)
    if wp.abs(length) >= epsilons[0]:
        x = wp.clamp(
            (abscissa - segment_starts[segment]) / length,
            wp.float64(0.0),
            wp.float64(1.0),
        )
    cell = int(0)
    i = int(0)
    while i < num_cells + 1:
        if x >= integration_points[segment, i]:
            cell = i
        i += 1
    cell = wp.max(0, wp.min(cell, num_cells - 1))
    x_base = integration_points[segment, cell]
    width = x - x_base
    ds = width * length
    node_item = (environment * num_segments + segment) * (num_cells + 1) + cell
    base_pose = _load_node_pose(node_pose, node_item)
    xi1 = Vec6d()
    xi2 = Vec6d()
    local = int(0)
    reference_item = segment * num_cells + cell
    if strain.kinds.shape[0] > 0:
        xi1 = strain_value(
            strain, segment, x_base + magnus_points[0] * width, q, environment, length
        )
        xi2 = strain_value(
            strain, segment, x_base + magnus_points[1] * width, q, environment, length
        )
    else:
        while local < link_local_to_global.shape[1]:
            global_index = link_local_to_global[segment, local]
            coordinate = wp.float64(0.0)
            if global_index >= 0:
                coordinate = q[environment, global_index]
            basis_row = link_basis_rows[segment, local]
            if basis_row >= 0:
                x1 = x_base + magnus_points[0] * width
                x2 = x_base + magnus_points[1] * width
                xi1[basis_row] += (
                    _basis_column_value(
                        basis_type_index,
                        basis_active_params,
                        basis_order_params,
                        link_basis_rows,
                        segment_lengths,
                        scale_rotations_array[0],
                        segment,
                        local,
                        x1,
                    )
                    * coordinate
                )
                xi2[basis_row] += (
                    _basis_column_value(
                        basis_type_index,
                        basis_active_params,
                        basis_order_params,
                        link_basis_rows,
                        segment_lengths,
                        scale_rotations_array[0],
                        segment,
                        local,
                        x2,
                    )
                    * coordinate
                )
            local += 1
    row = int(0)
    while row < SPATIAL_DIM:
        xi1[row] += link_reference_z1[reference_item, row]
        xi2[row] += link_reference_z2[reference_item, row]
        row += 1
    coefficient = wp.sqrt(wp.float64(3.0)) * ds * ds / wp.float64(12.0)
    magnus = ds * wp.float64(0.5) * (xi1 + xi2) + coefficient * _ad_action(xi1, xi2)
    pose = base_pose * _exponential_transform(magnus)
    row = int(0)
    while row < 4:
        column = int(0)
        while column < 4:
            poses[environment, sample, row, column] = pose[row, column]
            column += 1
        row += 1


@wp.struct
class GVSPoseSamplesData:
    """Buffers for GVS pose samples.

    Array fields are non-owning views; the caller must retain their allocations
    for every launch and captured graph. Homogeneous kernels receive this struct
    directly with batched fields spanning E worlds and shared structural fields.
    Packed kernels select it from a device array with E = 1 per descriptor; each
    descriptor may have its own structural dimensions and parameter values.

    Attributes:
        q: Batched active configurations ``(E, D)``.
        s: Per-environment abscissae with shape ``(E, N)``.
        link_local_to_global: Padded local-to-active link-coordinate map.
        link_basis_rows: Spatial row occupied by every local basis column.
        link_reference_z1: Reference strain at first Magnus nodes.
        link_reference_z2: Reference strain at second Magnus nodes.
        segment_lengths: Physical link lengths.
        segment_starts: Cumulative link-start positions.
        integration_points: Normalized cell-boundary coordinates.
        basis_type_index: Basis-family index for every segment.
        basis_active_params: Per-row basis activation parameters.
        basis_order_params: Per-row basis-order parameters.
        magnus_points: Two normalized Gauss points within a partial cell.
        scale_rotations_array: One-entry rotational-basis scaling flag.
        epsilons: Exponential and tangent thresholds.
        num_cells_array: One-entry array containing the padded cell count.
        node_pose: Precomputed flattened node poses.
        poses: Caller-owned SE(3) pose output.
    """

    strain: GVSStrainData
    q: wp.array2d[wp.float64]
    s: wp.array2d[wp.float64]
    link_local_to_global: wp.array2d[wp.int32]
    link_basis_rows: wp.array2d[wp.int32]
    link_reference_z1: wp.array2d[wp.float64]
    link_reference_z2: wp.array2d[wp.float64]
    segment_lengths: wp.array[wp.float64]
    segment_starts: wp.array[wp.float64]
    integration_points: wp.array2d[wp.float64]
    basis_type_index: wp.array[wp.int32]
    basis_active_params: wp.array2d[wp.float64]
    basis_order_params: wp.array2d[wp.float64]
    magnus_points: wp.array[wp.float64]
    scale_rotations_array: wp.array[wp.int32]
    epsilons: wp.array[wp.float64]
    num_cells_array: wp.array[wp.int32]
    node_pose: wp.array2d[wp.float64]
    poses: wp.array4d[wp.float64]


@wp.kernel(enable_backward=False)
def homogeneous_gvs_pose_samples_kernel(data: GVSPoseSamplesData):
    """Evaluate sampled poses for a homogeneous batch.

    All worlds use the same structural dimensions and coordinate layout. Dimensions:
    E = worlds, N = samples, D = coordinates.

    Shared across worlds: ``link_local_to_global``, ``link_basis_rows``,
    ``link_reference_z1``, ``link_reference_z2``, ``segment_lengths``,
    ``segment_starts``, ``integration_points``, ``basis_type_index``,
    ``basis_active_params``, ``basis_order_params``, ``magnus_points``,
    ``scale_rotations_array``, ``epsilons``, ``num_cells_array``.

    State, computed operator, workspace and output arrays carry the world axis,
    either explicitly or flattened as documented by the struct. Values may differ by
    world.

    Launch with ``dim=(E, N)``: one thread per world/sample pair.

    Args:
        data: Shared GVSPoseSamplesData layout referencing the complete homogeneous
            batch (E worlds). See the struct for field shapes and ownership.

    Returns:
        None. Pose outputs are written in place.
    """
    environment, sample = wp.tid()
    gvs_pose_samples_at(
        data.strain,
        environment,
        sample,
        data.q,
        data.s,
        data.link_local_to_global,
        data.link_basis_rows,
        data.link_reference_z1,
        data.link_reference_z2,
        data.segment_lengths,
        data.segment_starts,
        data.integration_points,
        data.basis_type_index,
        data.basis_active_params,
        data.basis_order_params,
        data.magnus_points,
        data.scale_rotations_array,
        data.epsilons,
        data.num_cells_array,
        data.node_pose,
        data.poses,
    )


@wp.kernel(enable_backward=False)
def packed_gvs_pose_samples_kernel(
    world_data: wp.array[GVSPoseSamplesData], work_items: wp.array[wp.vec3i]
):
    """Evaluate GVS poses without Jacobian recurrence or output work using packed world data.

    Each selected descriptor contains one world (E = 1). Structure and numerical
    model parameters may differ between worlds. Descriptors may share allocations
    when their values match.

    Launch with ``dim=len(work_items)``; each thread handles one work item.

    Args:
        world_data: Device array of per-world data views, including caller-owned
            outputs and workspaces. Keep every referenced allocation alive.
        work_items: INT32 triples ``(world_index, local_index, 0)``. The local
            index is local sample. The third component is reserved.

    Returns:
        None. Pose outputs are written in place.
    """
    item = wp.tid()
    entry = work_items[item]
    data = world_data[entry[0]]
    gvs_pose_samples_at(
        data.strain,
        0,
        entry[1],
        data.q,
        data.s,
        data.link_local_to_global,
        data.link_basis_rows,
        data.link_reference_z1,
        data.link_reference_z2,
        data.segment_lengths,
        data.segment_starts,
        data.integration_points,
        data.basis_type_index,
        data.basis_active_params,
        data.basis_order_params,
        data.magnus_points,
        data.scale_rotations_array,
        data.epsilons,
        data.num_cells_array,
        data.node_pose,
        data.poses,
    )


@wp.func
def write_gvs_sample_jacobian(
    strain: GVSStrainData,
    q: wp.array2d[wp.float64],
    environment: int,
    sample: int,
    segment: int,
    node_item: int,
    x_base: wp.float64,
    width: wp.float64,
    ds: wp.float64,
    magnus: Vec6d,
    xi1: Vec6d,
    xi2: Vec6d,
    pose: wp.mat44d,
    link_global_to_local: wp.array2d[wp.int32],
    link_basis_rows: wp.array2d[wp.int32],
    segment_lengths: wp.array[wp.float64],
    basis_type_index: wp.array[wp.int32],
    basis_active_params: wp.array2d[wp.float64],
    basis_order_params: wp.array2d[wp.float64],
    magnus_points: wp.array[wp.float64],
    scale_rotations_array: wp.array[wp.int32],
    node_jacobian: wp.array2d[wp.float64],
    jacobians: wp.array4d[wp.float64],
):
    """Write one GVS inertial Jacobian from a partial-cell state.

    Args:
        strain: Native strain descriptor used to evaluate configuration-dependent samples.
        q: Batched internal configuration coordinates in native execution order.
        environment: Environment index.
        sample: Backbone-sample index.
        segment: Segment owning the sample.
        node_item: Flattened boundary-state index.
        x_base: Normalized coordinate at the active cell base.
        width: Normalized partial-cell width.
        ds: Physical partial-cell width.
        magnus: Partial-cell Magnus vector.
        xi1: Strain at the first partial-cell Magnus node.
        xi2: Strain at the second partial-cell Magnus node.
        pose: Absolute SE(3) pose at the sample.
        link_global_to_local: Active-to-local link-coordinate map.
        link_basis_rows: Spatial row occupied by each local basis column.
        segment_lengths: Physical link lengths.
        basis_type_index: Basis-family index for every segment.
        basis_active_params: Per-row basis activation parameters.
        basis_order_params: Per-row basis-order parameters.
        magnus_points: Two normalized Gauss points within a partial cell.
        scale_rotations_array: One-entry rotational-basis scaling flag.
        node_jacobian: Precomputed flattened boundary body Jacobians.
        jacobians: Caller-owned inertial-Jacobian output.

    Returns:
        None. One Jacobian output slice is written in place.
    """

    omega = wp.vec3d(magnus[0], magnus[1], magnus[2])
    linear = wp.vec3d(magnus[3], magnus[4], magnus[5])
    angle_sq = wp.dot(omega, omega)
    coefficients = _left_coefficients(angle_sq)
    exponential_coefficients = _forward_coefficients(angle_sq)
    translation = _translation(omega, linear, exponential_coefficients)
    commutator_coefficient = wp.sqrt(wp.float64(3.0)) * ds * ds / wp.float64(12.0)
    x1 = x_base + magnus_points[0] * width
    x2 = x_base + magnus_points[1] * width
    for column in range(jacobians.shape[3]):
        tangent = Vec6d()
        local = link_global_to_local[segment, column]
        if local >= 0:
            if strain.kinds.shape[0] > 0:
                basis_z1 = strain_column(
                    strain, segment, x1, q, environment, local, segment_lengths[segment]
                )
                basis_z2 = strain_column(
                    strain, segment, x2, q, environment, local, segment_lengths[segment]
                )
                magnus_basis = ds * wp.float64(0.5) * (
                    basis_z1 + basis_z2
                ) + commutator_coefficient * (
                    _ad_action(xi1, basis_z2) - _ad_action(xi2, basis_z1)
                )
                tangent = _left_action(magnus, magnus_basis, coefficients)
            else:
                basis_row = link_basis_rows[segment, local]
                if basis_row >= 0:
                    value_z1 = _basis_column_value(
                        basis_type_index,
                        basis_active_params,
                        basis_order_params,
                        link_basis_rows,
                        segment_lengths,
                        scale_rotations_array[0],
                        segment,
                        local,
                        x1,
                    )
                    value_z2 = _basis_column_value(
                        basis_type_index,
                        basis_active_params,
                        basis_order_params,
                        link_basis_rows,
                        segment_lengths,
                        scale_rotations_array[0],
                        segment,
                        local,
                        x2,
                    )
                    basis_z1 = Vec6d()
                    basis_z2 = Vec6d()
                    basis_z1[basis_row] = value_z1
                    basis_z2[basis_row] = value_z2
                    magnus_basis = ds * wp.float64(0.5) * (
                        basis_z1 + basis_z2
                    ) + commutator_coefficient * (
                        _ad_action(xi1, basis_z2) - _ad_action(xi2, basis_z1)
                    )
                    tangent = _left_action(magnus, magnus_basis, coefficients)
        source = Vec6d()
        for k in range(SPATIAL_DIM):
            source[k] = node_jacobian[node_item * SPATIAL_DIM + k, column] + tangent[k]
        body = _adjoint_inverse_action(
            omega,
            translation,
            angle_sq,
            exponential_coefficients,
            source,
        )
        for row in range(SPATIAL_DIM):
            local_row = row if row < 3 else row - 3
            offset = 0 if row < 3 else 3
            output = wp.float64(0.0)
            for k in range(3):
                output += pose[local_row, k] * body[offset + k]
            jacobians[environment, sample, row, column] = output


@wp.func
def gvs_jacobian_samples_at(
    strain: GVSStrainData,
    environment: int,
    sample: int,
    q: wp.array2d[wp.float64],
    s: wp.array2d[wp.float64],
    link_local_to_global: wp.array2d[wp.int32],
    link_global_to_local: wp.array2d[wp.int32],
    link_basis_rows: wp.array2d[wp.int32],
    link_reference_z1: wp.array2d[wp.float64],
    link_reference_z2: wp.array2d[wp.float64],
    segment_lengths: wp.array[wp.float64],
    segment_starts: wp.array[wp.float64],
    integration_points: wp.array2d[wp.float64],
    basis_type_index: wp.array[wp.int32],
    basis_active_params: wp.array2d[wp.float64],
    basis_order_params: wp.array2d[wp.float64],
    magnus_points: wp.array[wp.float64],
    scale_rotations_array: wp.array[wp.int32],
    epsilons: wp.array[wp.float64],
    num_cells_array: wp.array[wp.int32],
    node_pose: wp.array2d[wp.float64],
    node_jacobian: wp.array2d[wp.float64],
    jacobians: wp.array4d[wp.float64],
):
    """Evaluate GVS inertial Jacobians without pose output writes.

    Explicit indices address the supplied array views. Homogeneous wrappers pass the
    full batch; packed wrappers pass one world's views and local indices.

    Args:
        strain: Native strain descriptor used to evaluate configuration-dependent samples.
        environment: Batch row in the supplied arrays; use zero for a single-world view.
        sample: Sample index within the selected environment.
        q: Batched active configurations ``(E, D)``.
        s: Per-environment abscissae with shape ``(E, N)``.
        link_local_to_global: Padded local-to-active link-coordinate map.
        link_global_to_local: Active-to-local link-coordinate map.
        link_basis_rows: Spatial row occupied by every local basis column.
        link_reference_z1: Reference strain at first Magnus nodes.
        link_reference_z2: Reference strain at second Magnus nodes.
        segment_lengths: Physical link lengths.
        segment_starts: Cumulative link-start positions.
        integration_points: Normalized cell-boundary coordinates.
        basis_type_index: Basis-family index for every segment.
        basis_active_params: Per-row basis activation parameters.
        basis_order_params: Per-row basis-order parameters.
        magnus_points: Two normalized Gauss points within a partial cell.
        scale_rotations_array: One-entry rotational-basis scaling flag.
        epsilons: Exponential and tangent thresholds.
        num_cells_array: One-entry array containing the padded cell count.
        node_pose: Precomputed flattened node poses.
        node_jacobian: Precomputed flattened boundary body Jacobians.
        jacobians: Caller-owned inertial-Jacobian output.

    Returns:
        None. Jacobian outputs are written in place.
    """
    num_segments = segment_lengths.shape[0]
    num_cells = num_cells_array[0]
    abscissa = s[environment, sample]
    segment = int(0)
    i = int(0)
    while i < num_segments + 1:
        if abscissa > segment_starts[i]:
            segment = i
        i += 1
    segment = wp.max(0, wp.min(segment, num_segments - 1))
    length = segment_lengths[segment]
    x = wp.float64(0.0)
    if wp.abs(length) >= epsilons[0]:
        x = wp.clamp(
            (abscissa - segment_starts[segment]) / length,
            wp.float64(0.0),
            wp.float64(1.0),
        )
    cell = int(0)
    i = int(0)
    while i < num_cells + 1:
        if x >= integration_points[segment, i]:
            cell = i
        i += 1
    cell = wp.max(0, wp.min(cell, num_cells - 1))
    x_base = integration_points[segment, cell]
    width = x - x_base
    ds = width * length
    node_item = (environment * num_segments + segment) * (num_cells + 1) + cell
    base_pose = _load_node_pose(node_pose, node_item)
    xi1 = Vec6d()
    xi2 = Vec6d()
    local = int(0)
    reference_item = segment * num_cells + cell
    if strain.kinds.shape[0] > 0:
        xi1 = strain_value(
            strain, segment, x_base + magnus_points[0] * width, q, environment, length
        )
        xi2 = strain_value(
            strain, segment, x_base + magnus_points[1] * width, q, environment, length
        )
    else:
        while local < link_local_to_global.shape[1]:
            global_index = link_local_to_global[segment, local]
            coordinate = wp.float64(0.0)
            if global_index >= 0:
                coordinate = q[environment, global_index]
            basis_row = link_basis_rows[segment, local]
            if basis_row >= 0:
                x1 = x_base + magnus_points[0] * width
                x2 = x_base + magnus_points[1] * width
                xi1[basis_row] += (
                    _basis_column_value(
                        basis_type_index,
                        basis_active_params,
                        basis_order_params,
                        link_basis_rows,
                        segment_lengths,
                        scale_rotations_array[0],
                        segment,
                        local,
                        x1,
                    )
                    * coordinate
                )
                xi2[basis_row] += (
                    _basis_column_value(
                        basis_type_index,
                        basis_active_params,
                        basis_order_params,
                        link_basis_rows,
                        segment_lengths,
                        scale_rotations_array[0],
                        segment,
                        local,
                        x2,
                    )
                    * coordinate
                )
            local += 1
    row = int(0)
    while row < SPATIAL_DIM:
        xi1[row] += link_reference_z1[reference_item, row]
        xi2[row] += link_reference_z2[reference_item, row]
        row += 1
    coefficient = wp.sqrt(wp.float64(3.0)) * ds * ds / wp.float64(12.0)
    magnus = ds * wp.float64(0.5) * (xi1 + xi2) + coefficient * _ad_action(xi1, xi2)
    pose = base_pose * _exponential_transform(magnus)
    write_gvs_sample_jacobian(
        strain,
        q,
        environment,
        sample,
        segment,
        node_item,
        x_base,
        width,
        ds,
        magnus,
        xi1,
        xi2,
        pose,
        link_global_to_local,
        link_basis_rows,
        segment_lengths,
        basis_type_index,
        basis_active_params,
        basis_order_params,
        magnus_points,
        scale_rotations_array,
        node_jacobian,
        jacobians,
    )


@wp.struct
class GVSJacobianSamplesData:
    """Buffers for GVS jacobian samples.

    Array fields are non-owning views; the caller must retain their allocations
    for every launch and captured graph. Homogeneous kernels receive this struct
    directly with batched fields spanning E worlds and shared structural fields.
    Packed kernels select it from a device array with E = 1 per descriptor; each
    descriptor may have its own structural dimensions and parameter values.

    Attributes:
        q: Batched active configurations ``(E, D)``.
        s: Per-environment abscissae with shape ``(E, N)``.
        link_local_to_global: Padded local-to-active link-coordinate map.
        link_global_to_local: Active-to-local link-coordinate map.
        link_basis_rows: Spatial row occupied by every local basis column.
        link_reference_z1: Reference strain at first Magnus nodes.
        link_reference_z2: Reference strain at second Magnus nodes.
        segment_lengths: Physical link lengths.
        segment_starts: Cumulative link-start positions.
        integration_points: Normalized cell-boundary coordinates.
        basis_type_index: Basis-family index for every segment.
        basis_active_params: Per-row basis activation parameters.
        basis_order_params: Per-row basis-order parameters.
        magnus_points: Two normalized Gauss points within a partial cell.
        scale_rotations_array: One-entry rotational-basis scaling flag.
        epsilons: Exponential and tangent thresholds.
        num_cells_array: One-entry array containing the padded cell count.
        node_pose: Precomputed flattened node poses.
        node_jacobian: Precomputed flattened boundary body Jacobians.
        jacobians: Caller-owned inertial-Jacobian output.
    """

    strain: GVSStrainData
    q: wp.array2d[wp.float64]
    s: wp.array2d[wp.float64]
    link_local_to_global: wp.array2d[wp.int32]
    link_global_to_local: wp.array2d[wp.int32]
    link_basis_rows: wp.array2d[wp.int32]
    link_reference_z1: wp.array2d[wp.float64]
    link_reference_z2: wp.array2d[wp.float64]
    segment_lengths: wp.array[wp.float64]
    segment_starts: wp.array[wp.float64]
    integration_points: wp.array2d[wp.float64]
    basis_type_index: wp.array[wp.int32]
    basis_active_params: wp.array2d[wp.float64]
    basis_order_params: wp.array2d[wp.float64]
    magnus_points: wp.array[wp.float64]
    scale_rotations_array: wp.array[wp.int32]
    epsilons: wp.array[wp.float64]
    num_cells_array: wp.array[wp.int32]
    node_pose: wp.array2d[wp.float64]
    node_jacobian: wp.array2d[wp.float64]
    jacobians: wp.array4d[wp.float64]


@wp.kernel(enable_backward=False)
def homogeneous_gvs_jacobian_samples_kernel(data: GVSJacobianSamplesData):
    """Evaluate sampled Jacobians for a homogeneous batch.

    All worlds use the same structural dimensions and coordinate layout. Dimensions:
    E = worlds, N = samples, D = coordinates.

    Shared across worlds: ``link_local_to_global``, ``link_global_to_local``,
    ``link_basis_rows``, ``link_reference_z1``, ``link_reference_z2``,
    ``segment_lengths``, ``segment_starts``, ``integration_points``,
    ``basis_type_index``, ``basis_active_params``, ``basis_order_params``,
    ``magnus_points``, ``scale_rotations_array``, ``epsilons``, ``num_cells_array``.

    State, computed operator, workspace and output arrays carry the world axis,
    either explicitly or flattened as documented by the struct. Values may differ by
    world.

    Launch with ``dim=(E, N)``: one thread per world/sample pair.

    Args:
        data: Shared GVSJacobianSamplesData layout referencing the complete homogeneous
            batch (E worlds). See the struct for field shapes and ownership.

    Returns:
        None. Jacobian outputs are written in place.
    """
    environment, sample = wp.tid()
    gvs_jacobian_samples_at(
        data.strain,
        environment,
        sample,
        data.q,
        data.s,
        data.link_local_to_global,
        data.link_global_to_local,
        data.link_basis_rows,
        data.link_reference_z1,
        data.link_reference_z2,
        data.segment_lengths,
        data.segment_starts,
        data.integration_points,
        data.basis_type_index,
        data.basis_active_params,
        data.basis_order_params,
        data.magnus_points,
        data.scale_rotations_array,
        data.epsilons,
        data.num_cells_array,
        data.node_pose,
        data.node_jacobian,
        data.jacobians,
    )


@wp.kernel(enable_backward=False)
def packed_gvs_jacobian_samples_kernel(
    world_data: wp.array[GVSJacobianSamplesData],
    work_items: wp.array[wp.vec3i],
):
    """Evaluate GVS inertial Jacobians without pose output writes using packed world data.

    Each selected descriptor contains one world (E = 1). Structure and numerical
    model parameters may differ between worlds. Descriptors may share allocations
    when their values match.

    Launch with ``dim=len(work_items)``; each thread handles one work item.

    Args:
        world_data: Device array of per-world data views, including caller-owned
            outputs and workspaces. Keep every referenced allocation alive.
        work_items: INT32 triples ``(world_index, local_index, 0)``. The local
            index is local sample. The third component is reserved.

    Returns:
        None. Jacobian outputs are written in place.
    """
    item = wp.tid()
    entry = work_items[item]
    data = world_data[entry[0]]
    gvs_jacobian_samples_at(
        data.strain,
        0,
        entry[1],
        data.q,
        data.s,
        data.link_local_to_global,
        data.link_global_to_local,
        data.link_basis_rows,
        data.link_reference_z1,
        data.link_reference_z2,
        data.segment_lengths,
        data.segment_starts,
        data.integration_points,
        data.basis_type_index,
        data.basis_active_params,
        data.basis_order_params,
        data.magnus_points,
        data.scale_rotations_array,
        data.epsilons,
        data.num_cells_array,
        data.node_pose,
        data.node_jacobian,
        data.jacobians,
    )


@wp.func
def segment_start_at(lengths: wp.array[wp.float64], index: int) -> wp.float64:
    """Compute a physical segment boundary from preceding lengths.

    Args:
        lengths: Physical segment lengths [m].
        index: Boundary index, including the terminal boundary.

    Returns:
        Arc length [m] of the boundary.
    """
    value = wp.float64(0.0)
    for j in range(index):
        value += lengths[j]
    return value


@wp.func
def material_sample_at(
    lengths: wp.array[wp.float64],
    starts: wp.array[wp.float64],
    segment: int,
    fraction: wp.float64,
) -> wp.float64:
    """Map one fixed material coordinate to its current physical abscissa.

    Args:
        lengths: Physical segment lengths [m].
        starts: Cumulative segment boundaries [m].
        segment: Fixed segment identity.
        fraction: Normalized material coordinate in that segment.

    Returns:
        Physical sample position [m].
    """
    return starts[segment] + fraction * lengths[segment]


@wp.kernel(enable_backward=True)
def segment_starts_kernel(lengths: wp.array[wp.float64], starts: wp.array[wp.float64]):
    """Compute retained cumulative physical segment boundaries.

    Args:
        lengths: Physical segment lengths [m].
        starts: Output boundaries [m], with one more entry than lengths.

    Returns:
        None. Writes each boundary using a linear prefix reduction.
    """
    index = wp.tid()
    starts[index] = segment_start_at(lengths, index)


@wp.kernel(enable_backward=True)
def material_samples_kernel(
    lengths: wp.array[wp.float64],
    starts: wp.array[wp.float64],
    segments: wp.array[wp.int32],
    fractions: wp.array[wp.float64],
    samples: wp.array2d[wp.float64],
):
    """Move material samples with their segment's design length.

    Args:
        lengths: Physical segment lengths [m].
        starts: Cumulative segment boundaries [m].
        segments: Fixed segment identity per sample.
        fractions: Fixed normalized material coordinate per sample.
        samples: Output physical abscissae (1,samples) [m].

    Returns:
        None. Writes differentiable physical sample locations.
    """
    i = wp.tid()
    s = segments[i]
    samples[0, i] = material_sample_at(lengths, starts, s, fractions[i])


@wp.func
def sample_interval(abscissa: wp.float64, starts: wp.array[wp.float64], count: int):
    """Find the clamped segment index for a material sample.

    Args:
        abscissa: Physical sample coordinate [m].
        starts: Cumulative segment starts, including the terminal boundary.
        count: Number of segments.

    Returns:
        Segment index. Selection is discrete; derivatives apply within a segment.
    """
    segment = int(0)
    for i in range(count + 1):
        if abscissa > starts[i]:
            segment = i
    return wp.max(0, wp.min(segment, count - 1))


@wp.func
def sample_cell(
    x: wp.float64, points: wp.array2d[wp.float64], segment: int, count: int
):
    """Find the clamped integration cell of a normalized material coordinate.

    Args:
        x: Normalized coordinate in the segment.
        points: Per-segment normalized integration boundaries.
        segment: Selected segment index.
        count: Number of integration cells.

    Returns:
        Cell index. Selection is discrete; derivatives apply within a cell.
    """
    cell = int(0)
    for i in range(count + 1):
        if x >= points[segment, i]:
            cell = i
    return wp.max(0, wp.min(cell, count - 1))


@wp.func
def sample_strain_at(
    strain: GVSStrainData,
    q: wp.array2d[wp.float64],
    environment: int,
    segment: int,
    x: wp.float64,
    link_local_to_global: wp.array2d[wp.int32],
    link_basis_rows: wp.array2d[wp.int32],
    segment_lengths: wp.array[wp.float64],
    basis_type_index: wp.array[wp.int32],
    basis_active_params: wp.array2d[wp.float64],
    basis_order_params: wp.array2d[wp.float64],
    scale_rotations: int,
) -> Vec6d:
    """Evaluate the strain increment before nonlinear partial-cell operations.

    Args:
        strain: Native strain descriptor, or an empty legacy descriptor.
        q: Global internal configurations (E,Ni).
        environment: Configuration row index.
        segment: Selected segment index.
        x: Normalized sample coordinate within the segment.
        link_local_to_global: Segment-local to global coordinate map.
        link_basis_rows: Spatial row of each legacy basis column.
        segment_lengths: Physical lengths [m].
        basis_type_index: Per-segment legacy basis families.
        basis_active_params: Legacy active-component metadata.
        basis_order_params: Legacy basis orders.
        scale_rotations: Whether rotational strains are scaled by inverse length.

    Returns:
        Six-component strain increment, excluding the reference strain.
    """
    if strain.kinds.shape[0] > 0:
        return strain_value(
            strain, segment, x, q, environment, segment_lengths[segment]
        )
    result = Vec6d()
    for local in range(link_local_to_global.shape[1]):
        global_index = link_local_to_global[segment, local]
        row = link_basis_rows[segment, local]
        if global_index >= 0 and row >= 0:
            value = _basis_column_value(
                basis_type_index,
                basis_active_params,
                basis_order_params,
                link_basis_rows,
                segment_lengths,
                scale_rotations,
                segment,
                local,
                x,
            )
            result[row] += value * q[environment, global_index]
    return result


@wp.func
def gvs_samples_at(
    strain: GVSStrainData,
    environment: int,
    sample: int,
    q: wp.array2d[wp.float64],
    s: wp.array2d[wp.float64],
    link_local_to_global: wp.array2d[wp.int32],
    link_global_to_local: wp.array2d[wp.int32],
    link_basis_rows: wp.array2d[wp.int32],
    link_reference_z1: wp.array2d[wp.float64],
    link_reference_z2: wp.array2d[wp.float64],
    segment_lengths: wp.array[wp.float64],
    segment_starts: wp.array[wp.float64],
    integration_points: wp.array2d[wp.float64],
    basis_type_index: wp.array[wp.int32],
    basis_active_params: wp.array2d[wp.float64],
    basis_order_params: wp.array2d[wp.float64],
    magnus_points: wp.array[wp.float64],
    scale_rotations_array: wp.array[wp.int32],
    epsilons: wp.array[wp.float64],
    num_cells_array: wp.array[wp.int32],
    node_pose: wp.array2d[wp.float64],
    node_jacobian: wp.array2d[wp.float64],
    poses: wp.array4d[wp.float64],
    jacobians: wp.array4d[wp.float64],
):
    """Evaluate fused GVS poses and inertial Jacobians at runtime samples.

    Explicit indices address the supplied array views. Homogeneous wrappers pass the
    full batch; packed wrappers pass one world's views and local indices.

    Args:
        strain: Native strain descriptor used to evaluate configuration-dependent samples.
        environment: Batch row in the supplied arrays; use zero for a single-world view.
        sample: Sample index within the selected environment.
        q: Batched active configurations ``(E, D)``.
        s: Per-environment abscissae with shape ``(E, N)``.
        link_local_to_global: Padded local-to-active link-coordinate map.
        link_global_to_local: Active-to-local link-coordinate map.
        link_basis_rows: Spatial row occupied by every local basis column.
        link_reference_z1: Reference strain at first Magnus nodes.
        link_reference_z2: Reference strain at second Magnus nodes.
        segment_lengths: Physical link lengths.
        segment_starts: Cumulative link-start positions.
        integration_points: Normalized cell-boundary coordinates.
        basis_type_index: Basis-family index for every segment.
        basis_active_params: Per-row basis activation parameters.
        basis_order_params: Per-row basis-order parameters.
        magnus_points: Two normalized Gauss points within a partial cell.
        scale_rotations_array: One-entry rotational-basis scaling flag.
        epsilons: Exponential and tangent thresholds.
        num_cells_array: One-entry array containing the padded cell count.
        node_pose: Precomputed flattened node poses.
        node_jacobian: Precomputed flattened boundary body Jacobians.
        poses: Caller-owned SE(3) pose output.
        jacobians: Caller-owned inertial-Jacobian output.

    Returns:
        None. Fused outputs are written in place.
    """
    num_segments = segment_lengths.shape[0]
    num_cells = num_cells_array[0]
    abscissa = s[environment, sample]
    segment = sample_interval(abscissa, segment_starts, num_segments)
    length = segment_lengths[segment]
    x = wp.float64(0.0)
    if wp.abs(length) >= epsilons[0]:
        x = wp.clamp(
            (abscissa - segment_starts[segment]) / length,
            wp.float64(0.0),
            wp.float64(1.0),
        )
    cell = sample_cell(x, integration_points, segment, num_cells)
    x_base = integration_points[segment, cell]
    width = x - x_base
    ds = width * length
    node_item = (environment * num_segments + segment) * (num_cells + 1) + cell
    base_pose = _load_node_pose(node_pose, node_item)
    magnus = Vec6d()
    reference_item = segment * num_cells + cell
    xi1 = sample_strain_at(
        strain,
        q,
        environment,
        segment,
        x_base + magnus_points[0] * width,
        link_local_to_global,
        link_basis_rows,
        segment_lengths,
        basis_type_index,
        basis_active_params,
        basis_order_params,
        scale_rotations_array[0],
    )
    xi2 = sample_strain_at(
        strain,
        q,
        environment,
        segment,
        x_base + magnus_points[1] * width,
        link_local_to_global,
        link_basis_rows,
        segment_lengths,
        basis_type_index,
        basis_active_params,
        basis_order_params,
        scale_rotations_array[0],
    )
    for row in range(SPATIAL_DIM):
        xi1[row] += link_reference_z1[reference_item, row]
        xi2[row] += link_reference_z2[reference_item, row]
    commutator_coefficient = wp.sqrt(wp.float64(3.0)) * ds * ds / wp.float64(12.0)
    magnus = ds * wp.float64(0.5) * (xi1 + xi2) + commutator_coefficient * _ad_action(
        xi1, xi2
    )
    relative = _exponential_transform(magnus)
    pose = base_pose * relative
    for row in range(4):
        for column in range(4):
            poses[environment, sample, row, column] = pose[row, column]
    write_gvs_sample_jacobian(
        strain,
        q,
        environment,
        sample,
        segment,
        node_item,
        x_base,
        width,
        ds,
        magnus,
        xi1,
        xi2,
        pose,
        link_global_to_local,
        link_basis_rows,
        segment_lengths,
        basis_type_index,
        basis_active_params,
        basis_order_params,
        magnus_points,
        scale_rotations_array,
        node_jacobian,
        jacobians,
    )


@wp.struct
class GVSSamplesData:
    """Buffers for GVS samples.

    Array fields are non-owning views; the caller must retain their allocations
    for every launch and captured graph. Homogeneous kernels receive this struct
    directly with batched fields spanning E worlds and shared structural fields.
    Packed kernels select it from a device array with E = 1 per descriptor; each
    descriptor may have its own structural dimensions and parameter values.

    Attributes:
        q: Batched active configurations ``(E, D)``.
        s: Per-environment abscissae with shape ``(E, N)``.
        link_local_to_global: Padded local-to-active link-coordinate map.
        link_global_to_local: Active-to-local link-coordinate map.
        link_basis_rows: Spatial row occupied by every local basis column.
        link_reference_z1: Reference strain at first Magnus nodes.
        link_reference_z2: Reference strain at second Magnus nodes.
        segment_lengths: Physical link lengths.
        segment_starts: Cumulative link-start positions.
        integration_points: Normalized cell-boundary coordinates.
        basis_type_index: Basis-family index for every segment.
        basis_active_params: Per-row basis activation parameters.
        basis_order_params: Per-row basis-order parameters.
        magnus_points: Two normalized Gauss points within a partial cell.
        scale_rotations_array: One-entry rotational-basis scaling flag.
        epsilons: Exponential and tangent thresholds.
        num_cells_array: One-entry array containing the padded cell count.
        node_pose: Precomputed flattened node poses.
        node_jacobian: Precomputed flattened boundary body Jacobians.
        poses: Caller-owned SE(3) pose output.
        jacobians: Caller-owned inertial-Jacobian output.
    """

    strain: GVSStrainData
    q: wp.array2d[wp.float64]
    s: wp.array2d[wp.float64]
    link_local_to_global: wp.array2d[wp.int32]
    link_global_to_local: wp.array2d[wp.int32]
    link_basis_rows: wp.array2d[wp.int32]
    link_reference_z1: wp.array2d[wp.float64]
    link_reference_z2: wp.array2d[wp.float64]
    segment_lengths: wp.array[wp.float64]
    segment_starts: wp.array[wp.float64]
    integration_points: wp.array2d[wp.float64]
    basis_type_index: wp.array[wp.int32]
    basis_active_params: wp.array2d[wp.float64]
    basis_order_params: wp.array2d[wp.float64]
    magnus_points: wp.array[wp.float64]
    scale_rotations_array: wp.array[wp.int32]
    epsilons: wp.array[wp.float64]
    num_cells_array: wp.array[wp.int32]
    node_pose: wp.array2d[wp.float64]
    node_jacobian: wp.array2d[wp.float64]
    poses: wp.array4d[wp.float64]
    jacobians: wp.array4d[wp.float64]


@wp.kernel(enable_backward=False)
def homogeneous_gvs_samples_kernel(data: GVSSamplesData):
    """Evaluate sampled poses and Jacobians for a homogeneous batch.

    All worlds use the same structural dimensions and coordinate layout. Dimensions:
    E = worlds, N = samples, D = coordinates.

    Shared across worlds: ``link_local_to_global``, ``link_global_to_local``,
    ``link_basis_rows``, ``link_reference_z1``, ``link_reference_z2``,
    ``segment_lengths``, ``segment_starts``, ``integration_points``,
    ``basis_type_index``, ``basis_active_params``, ``basis_order_params``,
    ``magnus_points``, ``scale_rotations_array``, ``epsilons``, ``num_cells_array``.

    State, computed operator, workspace and output arrays carry the world axis,
    either explicitly or flattened as documented by the struct. Values may differ by
    world.

    Launch with ``dim=(E, N)``: one thread per world/sample pair.

    Args:
        data: Shared GVSSamplesData layout referencing the complete homogeneous
            batch (E worlds). See the struct for field shapes and ownership.

    Returns:
        None. Fused outputs are written in place.
    """
    environment, sample = wp.tid()
    gvs_samples_at(
        data.strain,
        environment,
        sample,
        data.q,
        data.s,
        data.link_local_to_global,
        data.link_global_to_local,
        data.link_basis_rows,
        data.link_reference_z1,
        data.link_reference_z2,
        data.segment_lengths,
        data.segment_starts,
        data.integration_points,
        data.basis_type_index,
        data.basis_active_params,
        data.basis_order_params,
        data.magnus_points,
        data.scale_rotations_array,
        data.epsilons,
        data.num_cells_array,
        data.node_pose,
        data.node_jacobian,
        data.poses,
        data.jacobians,
    )


@wp.kernel(enable_backward=False)
def packed_gvs_samples_kernel(
    world_data: wp.array[GVSSamplesData], work_items: wp.array[wp.vec3i]
):
    """Evaluate fused GVS poses and inertial Jacobians at runtime samples using packed world data.

    Each selected descriptor contains one world (E = 1). Structure and numerical
    model parameters may differ between worlds. Descriptors may share allocations
    when their values match.

    Launch with ``dim=len(work_items)``; each thread handles one work item.

    Args:
        world_data: Device array of per-world data views, including caller-owned
            outputs and workspaces. Keep every referenced allocation alive.
        work_items: INT32 triples ``(world_index, local_index, 0)``. The local
            index is local sample. The third component is reserved.

    Returns:
        None. Fused outputs are written in place.
    """
    item = wp.tid()
    entry = work_items[item]
    data = world_data[entry[0]]
    gvs_samples_at(
        data.strain,
        0,
        entry[1],
        data.q,
        data.s,
        data.link_local_to_global,
        data.link_global_to_local,
        data.link_basis_rows,
        data.link_reference_z1,
        data.link_reference_z2,
        data.segment_lengths,
        data.segment_starts,
        data.integration_points,
        data.basis_type_index,
        data.basis_active_params,
        data.basis_order_params,
        data.magnus_points,
        data.scale_rotations_array,
        data.epsilons,
        data.num_cells_array,
        data.node_pose,
        data.node_jacobian,
        data.poses,
        data.jacobians,
    )


def launch_homogeneous_gvs_forward_kinematics(
    q: wp.array2d[wp.float64],
    s: wp.array2d[wp.float64],
    joint_adjoint: wp.array2d[wp.float64],
    cell_adjoint: wp.array2d[wp.float64],
    base_transform: wp.array2d[wp.float64],
    link_local_to_global: wp.array2d[wp.int32],
    link_basis_rows: wp.array2d[wp.int32],
    link_reference_z1: wp.array2d[wp.float64],
    link_reference_z2: wp.array2d[wp.float64],
    segment_lengths: wp.array[wp.float64],
    segment_starts: wp.array[wp.float64],
    integration_points: wp.array2d[wp.float64],
    basis_type_index: wp.array[wp.int32],
    basis_active_params: wp.array2d[wp.float64],
    basis_order_params: wp.array2d[wp.float64],
    magnus_points: wp.array[wp.float64],
    scale_rotations: wp.array[wp.int32],
    epsilons: wp.array[wp.float64],
    num_cells: wp.array[wp.int32],
    node_pose: wp.array2d[wp.float64],
    poses: wp.array4d[wp.float64],
):
    """Launch the GVS pose pipeline in a homogeneous batch.

    All worlds use the same structural dimensions and coordinate layout. Dimensions:
    E = worlds, N = samples, D = coordinates.

    Shared across worlds: ``base_transform``, ``link_local_to_global``,
    ``link_basis_rows``, ``link_reference_z1``, ``link_reference_z2``,
    ``segment_lengths``, ``segment_starts``, ``integration_points``,
    ``basis_type_index``, ``basis_active_params``, ``basis_order_params``,
    ``magnus_points``, ``scale_rotations``, ``epsilons``, ``num_cells``.

    State, computed operator, workspace and output arrays carry the world axis,
    either explicitly or flattened as documented in Args. Their values may differ by
    world.

    The launcher derives its work grid from these common dimensions and enqueues the
    homogeneous kernels on the current Warp stream.

    Args:
        q: Batched active configurations ``(E, D)``.
        s: Per-environment abscissae with shape ``(E, N)``.
        joint_adjoint: Flattened inverse adjoints for every joint.
        cell_adjoint: Flattened inverse adjoints for every full link cell.
        base_transform: Absolute robot base transform.
        link_local_to_global: Padded local-to-active link-coordinate map.
        link_basis_rows: Spatial row occupied by every local basis column.
        link_reference_z1: Reference strain at first full-cell Magnus nodes.
        link_reference_z2: Reference strain at second full-cell Magnus nodes.
        segment_lengths: Physical link lengths.
        segment_starts: Cumulative link-start positions.
        integration_points: Normalized cell-boundary coordinates.
        basis_type_index: Basis-family index for every segment.
        basis_active_params: Per-row basis activation parameters.
        basis_order_params: Per-row basis-order parameters.
        magnus_points: Two normalized Gauss points within a partial cell.
        scale_rotations: One-entry flag for rotational basis scaling.
        epsilons: Exponential and tangent thresholds.
        num_cells: One-entry array containing the padded cell count.
        node_pose: Caller-owned flattened node-pose workspace.
        poses: Caller-owned SE(3) pose output.

    Returns:
        None. Pose-only kernels are enqueued on the current Warp stream.
    """

    data = GVSNodePosesData()
    data.joint_adjoint = joint_adjoint
    data.cell_adjoint = cell_adjoint
    data.base_transform = base_transform
    data.segment_lengths = segment_lengths
    data.num_cells_array = num_cells
    data.node_pose = node_pose
    wp.launch(
        homogeneous_gvs_node_poses_kernel,
        dim=q.shape[0],
        inputs=[data],
    )
    data = GVSPoseSamplesData()
    data.q = q
    data.s = s
    data.link_local_to_global = link_local_to_global
    data.link_basis_rows = link_basis_rows
    data.link_reference_z1 = link_reference_z1
    data.link_reference_z2 = link_reference_z2
    data.segment_lengths = segment_lengths
    data.segment_starts = segment_starts
    data.integration_points = integration_points
    data.basis_type_index = basis_type_index
    data.basis_active_params = basis_active_params
    data.basis_order_params = basis_order_params
    data.magnus_points = magnus_points
    data.scale_rotations_array = scale_rotations
    data.epsilons = epsilons
    data.num_cells_array = num_cells
    data.node_pose = node_pose
    data.poses = poses
    wp.launch(
        homogeneous_gvs_pose_samples_kernel,
        dim=(q.shape[0], s.shape[1]),
        inputs=[data],
        block_dim=128,
    )


def _launch_gvs_node_states(
    q: wp.array2d[wp.float64],
    joint_adjoint: wp.array2d[wp.float64],
    joint_tangent: wp.array2d[wp.float64],
    cell_adjoint: wp.array2d[wp.float64],
    cell_tangent_local: wp.array2d[wp.float64],
    link_global_to_local: wp.array2d[wp.int32],
    base_transform: wp.array2d[wp.float64],
    num_cells: wp.array[wp.int32],
    block_dim: int,
    node_pose: wp.array2d[wp.float64],
    node_jacobian: wp.array2d[wp.float64],
) -> None:
    """Launch the device-appropriate schedule for the GVS state recurrence.

    Args:
        q: Batched active configurations, used for batch size and device.
        joint_adjoint: Flattened inverse adjoints for every joint.
        joint_tangent: Joint tangents in active coordinates.
        cell_adjoint: Flattened inverse adjoints for every full link cell.
        cell_tangent_local: Full-cell tangents in padded local coordinates.
        link_global_to_local: Active-to-local link-coordinate map.
        base_transform: Absolute robot base transform.
        num_cells: One-entry array containing the padded cell count.
        block_dim: CUDA threads in each cooperative environment block.
        node_pose: Caller-owned flattened node-pose workspace.
        node_jacobian: Caller-owned flattened body-Jacobian workspace.

    Returns:
        None. The recurrence kernel is enqueued on the current Warp stream.
    """

    data = GVSNodeStatesData()
    data.joint_adjoint = joint_adjoint
    data.joint_tangent = joint_tangent
    data.cell_adjoint = cell_adjoint
    data.cell_tangent_local = cell_tangent_local
    data.link_global_to_local = link_global_to_local
    data.base_transform = base_transform
    data.num_cells_array = num_cells
    data.node_pose = node_pose
    data.node_jacobian = node_jacobian
    if q.device.is_cuda:
        wp.launch_tiled(
            homogeneous_gvs_cooperative_node_states_kernel,
            dim=q.shape[0],
            inputs=[data],
            block_dim=block_dim,
        )
    else:
        wp.launch(
            homogeneous_gvs_node_states_kernel,
            dim=q.shape[0],
            inputs=[data],
        )


def launch_homogeneous_gvs_inertial_jacobians(
    q: wp.array2d[wp.float64],
    s: wp.array2d[wp.float64],
    joint_adjoint: wp.array2d[wp.float64],
    joint_tangent: wp.array2d[wp.float64],
    cell_adjoint: wp.array2d[wp.float64],
    cell_tangent_local: wp.array2d[wp.float64],
    base_transform: wp.array2d[wp.float64],
    link_local_to_global: wp.array2d[wp.int32],
    link_global_to_local: wp.array2d[wp.int32],
    link_basis_rows: wp.array2d[wp.int32],
    link_reference_z1: wp.array2d[wp.float64],
    link_reference_z2: wp.array2d[wp.float64],
    segment_lengths: wp.array[wp.float64],
    segment_starts: wp.array[wp.float64],
    integration_points: wp.array2d[wp.float64],
    basis_type_index: wp.array[wp.int32],
    basis_active_params: wp.array2d[wp.float64],
    basis_order_params: wp.array2d[wp.float64],
    magnus_points: wp.array[wp.float64],
    scale_rotations: wp.array[wp.int32],
    epsilons: wp.array[wp.float64],
    num_cells: wp.array[wp.int32],
    block_dim: int,
    node_pose: wp.array2d[wp.float64],
    node_jacobian: wp.array2d[wp.float64],
    jacobians: wp.array4d[wp.float64],
):
    """Launch GVS inertial Jacobians without pose output writes in a homogeneous batch.

    All worlds use the same structural dimensions and coordinate layout. Dimensions:
    E = worlds, N = samples, D = coordinates.

    Shared across worlds: ``base_transform``, ``link_local_to_global``,
    ``link_global_to_local``, ``link_basis_rows``, ``link_reference_z1``,
    ``link_reference_z2``, ``segment_lengths``, ``segment_starts``,
    ``integration_points``, ``basis_type_index``, ``basis_active_params``,
    ``basis_order_params``, ``magnus_points``, ``scale_rotations``, ``epsilons``,
    ``num_cells``, ``block_dim``.

    State, computed operator, workspace and output arrays carry the world axis,
    either explicitly or flattened as documented in Args. Their values may differ by
    world.

    The launcher derives its work grid from these common dimensions and enqueues the
    homogeneous kernels on the current Warp stream.

    Args:
        q: Batched active configurations ``(E, D)``.
        s: Per-environment abscissae with shape ``(E, N)``.
        joint_adjoint: Flattened inverse adjoints for every joint.
        joint_tangent: Joint tangents in active coordinates.
        cell_adjoint: Flattened inverse adjoints for every full link cell.
        cell_tangent_local: Full-cell tangents in padded local coordinates.
        base_transform: Absolute robot base transform.
        link_local_to_global: Padded local-to-active link-coordinate map.
        link_global_to_local: Active-to-local link-coordinate map.
        link_basis_rows: Spatial row occupied by every local basis column.
        link_reference_z1: Reference strain at first full-cell Magnus nodes.
        link_reference_z2: Reference strain at second full-cell Magnus nodes.
        segment_lengths: Physical link lengths.
        segment_starts: Cumulative link-start positions.
        integration_points: Normalized cell-boundary coordinates.
        basis_type_index: Basis-family index for every segment.
        basis_active_params: Per-row basis activation parameters.
        basis_order_params: Per-row basis-order parameters.
        magnus_points: Two normalized Gauss points within a partial cell.
        scale_rotations: One-entry flag for rotational basis scaling.
        epsilons: Exponential and tangent thresholds.
        num_cells: One-entry array containing the padded cell count.
        block_dim: CUDA threads in each cooperative environment block.
        node_pose: Caller-owned flattened node-pose workspace.
        node_jacobian: Caller-owned flattened body-Jacobian workspace.
        jacobians: Caller-owned inertial-Jacobian output.

    Returns:
        None. Jacobian kernels are enqueued on the current Warp stream.
    """

    _launch_gvs_node_states(
        q,
        joint_adjoint,
        joint_tangent,
        cell_adjoint,
        cell_tangent_local,
        link_global_to_local,
        base_transform,
        num_cells,
        block_dim,
        node_pose,
        node_jacobian,
    )
    data = GVSJacobianSamplesData()
    data.q = q
    data.s = s
    data.link_local_to_global = link_local_to_global
    data.link_global_to_local = link_global_to_local
    data.link_basis_rows = link_basis_rows
    data.link_reference_z1 = link_reference_z1
    data.link_reference_z2 = link_reference_z2
    data.segment_lengths = segment_lengths
    data.segment_starts = segment_starts
    data.integration_points = integration_points
    data.basis_type_index = basis_type_index
    data.basis_active_params = basis_active_params
    data.basis_order_params = basis_order_params
    data.magnus_points = magnus_points
    data.scale_rotations_array = scale_rotations
    data.epsilons = epsilons
    data.num_cells_array = num_cells
    data.node_pose = node_pose
    data.node_jacobian = node_jacobian
    data.jacobians = jacobians
    wp.launch(
        homogeneous_gvs_jacobian_samples_kernel,
        dim=(q.shape[0], s.shape[1]),
        inputs=[data],
        block_dim=128,
    )


def launch_homogeneous_gvs_kinematics(
    q: wp.array2d[wp.float64],
    s: wp.array2d[wp.float64],
    joint_adjoint: wp.array2d[wp.float64],
    joint_tangent: wp.array2d[wp.float64],
    cell_adjoint: wp.array2d[wp.float64],
    cell_tangent_local: wp.array2d[wp.float64],
    base_transform: wp.array2d[wp.float64],
    link_local_to_global: wp.array2d[wp.int32],
    link_global_to_local: wp.array2d[wp.int32],
    link_basis_rows: wp.array2d[wp.int32],
    link_reference_z1: wp.array2d[wp.float64],
    link_reference_z2: wp.array2d[wp.float64],
    segment_lengths: wp.array[wp.float64],
    segment_starts: wp.array[wp.float64],
    integration_points: wp.array2d[wp.float64],
    basis_type_index: wp.array[wp.int32],
    basis_active_params: wp.array2d[wp.float64],
    basis_order_params: wp.array2d[wp.float64],
    magnus_points: wp.array[wp.float64],
    scale_rotations: wp.array[wp.int32],
    epsilons: wp.array[wp.float64],
    num_cells: wp.array[wp.int32],
    block_dim: int,
    node_pose: wp.array2d[wp.float64],
    node_jacobian: wp.array2d[wp.float64],
    poses: wp.array4d[wp.float64],
    jacobians: wp.array4d[wp.float64],
):
    """Launch the GVS node recurrence and sample stage in a homogeneous batch.

    All worlds use the same structural dimensions and coordinate layout. Dimensions:
    E = worlds, N = samples, D = coordinates.

    Shared across worlds: ``base_transform``, ``link_local_to_global``,
    ``link_global_to_local``, ``link_basis_rows``, ``link_reference_z1``,
    ``link_reference_z2``, ``segment_lengths``, ``segment_starts``,
    ``integration_points``, ``basis_type_index``, ``basis_active_params``,
    ``basis_order_params``, ``magnus_points``, ``scale_rotations``, ``epsilons``,
    ``num_cells``, ``block_dim``.

    State, computed operator, workspace and output arrays carry the world axis,
    either explicitly or flattened as documented in Args. Their values may differ by
    world.

    The launcher derives its work grid from these common dimensions and enqueues the
    homogeneous kernels on the current Warp stream.

    Args:
        q: Batched active configurations ``(E, D)``.
        s: Per-environment abscissae with shape ``(E, N)``.
        joint_adjoint: Flattened inverse adjoints for every joint.
        joint_tangent: Joint tangents in active coordinates.
        cell_adjoint: Flattened inverse adjoints for every full link cell.
        cell_tangent_local: Full-cell tangents in padded local coordinates.
        base_transform: Absolute robot base transform.
        link_local_to_global: Padded local-to-active link-coordinate map.
        link_global_to_local: Active-to-local link-coordinate map.
        link_basis_rows: Spatial row occupied by every local basis column.
        link_reference_z1: Reference strain at first full-cell Magnus nodes.
        link_reference_z2: Reference strain at second full-cell Magnus nodes.
        segment_lengths: Physical link lengths.
        segment_starts: Cumulative link-start positions.
        integration_points: Normalized cell-boundary coordinates.
        basis_type_index: Basis-family index for every segment.
        basis_active_params: Per-row basis activation parameters.
        basis_order_params: Per-row basis-order parameters.
        magnus_points: Two normalized Gauss points within a partial cell.
        scale_rotations: One-entry flag for rotational basis scaling.
        epsilons: Exponential and tangent thresholds.
        num_cells: One-entry array containing the padded cell count.
        block_dim: CUDA threads in each cooperative environment block.
        node_pose: Caller-owned flattened node-pose workspace.
        node_jacobian: Caller-owned flattened body-Jacobian workspace.
        poses: Caller-owned SE(3) pose output.
        jacobians: Caller-owned inertial-Jacobian output.

    Returns:
        None. The two kernels are enqueued on the current Warp stream.
    """

    _launch_gvs_node_states(
        q,
        joint_adjoint,
        joint_tangent,
        cell_adjoint,
        cell_tangent_local,
        link_global_to_local,
        base_transform,
        num_cells,
        block_dim,
        node_pose,
        node_jacobian,
    )
    data = GVSSamplesData()
    data.q = q
    data.s = s
    data.link_local_to_global = link_local_to_global
    data.link_global_to_local = link_global_to_local
    data.link_basis_rows = link_basis_rows
    data.link_reference_z1 = link_reference_z1
    data.link_reference_z2 = link_reference_z2
    data.segment_lengths = segment_lengths
    data.segment_starts = segment_starts
    data.integration_points = integration_points
    data.basis_type_index = basis_type_index
    data.basis_active_params = basis_active_params
    data.basis_order_params = basis_order_params
    data.magnus_points = magnus_points
    data.scale_rotations_array = scale_rotations
    data.epsilons = epsilons
    data.num_cells_array = num_cells
    data.node_pose = node_pose
    data.node_jacobian = node_jacobian
    data.poses = poses
    data.jacobians = jacobians
    wp.launch(
        homogeneous_gvs_samples_kernel,
        dim=(q.shape[0], s.shape[1]),
        inputs=[data],
        block_dim=128,
    )


gvs_forward_kinematics = wp.jax_callable(
    launch_homogeneous_gvs_forward_kinematics, num_outputs=2
)
gvs_inertial_jacobians = wp.jax_callable(
    launch_homogeneous_gvs_inertial_jacobians, num_outputs=3
)
gvs_kinematics = wp.jax_callable(launch_homogeneous_gvs_kinematics, num_outputs=4)


__all__ = [
    "homogeneous_gvs_cooperative_node_states_kernel",
    "homogeneous_gvs_jacobian_samples_kernel",
    "homogeneous_gvs_node_poses_kernel",
    "homogeneous_gvs_node_states_kernel",
    "homogeneous_gvs_pose_samples_kernel",
    "homogeneous_gvs_samples_kernel",
    "launch_homogeneous_gvs_kinematics",
    "launch_homogeneous_gvs_forward_kinematics",
    "launch_homogeneous_gvs_inertial_jacobians",
]


__all__ += [
    "GVSNodePosesData",
    "packed_gvs_node_poses_kernel",
    "GVSNodeStatesData",
    "packed_gvs_node_states_kernel",
    "packed_gvs_cooperative_node_states_kernel",
    "GVSPoseSamplesData",
    "packed_gvs_pose_samples_kernel",
    "GVSJacobianSamplesData",
    "packed_gvs_jacobian_samples_kernel",
    "GVSSamplesData",
    "packed_gvs_samples_kernel",
]


@wp.kernel(enable_backward=False)
def packed_gvs_pose_samples_warp_kernel(
    world_data: wp.array[GVSPoseSamplesData], work_items: wp.array[wp.vec3i]
):
    """Evaluate GVS poses without Jacobian recurrence or output work using packed world data.

    Each selected descriptor contains one world (E = 1). Structure and numerical
    model parameters may differ between worlds. Descriptors may share allocations
    when their values match.

    Launch with ``dim=(len(work_items), 32)`` and ``block_dim=128``.
    Each entry starts a group of 32 independent samples; a bounds check
    skips samples beyond the end of that world.

    Args:
        world_data: Device array of per-world data views, including caller-owned
            outputs and workspaces. Keep every referenced allocation alive.
        work_items: INT32 triples ``(world_index, local_index, 0)``. The local
            index is first sample in a group of 32. The third component is reserved.

    Returns:
        None. Pose outputs are written in place.
    """
    item, lane = wp.tid()
    entry = work_items[item]
    data = world_data[entry[0]]
    sample = entry[1] + lane
    if sample < data.s.shape[1]:
        gvs_pose_samples_at(
            data.strain,
            0,
            sample,
            data.q,
            data.s,
            data.link_local_to_global,
            data.link_basis_rows,
            data.link_reference_z1,
            data.link_reference_z2,
            data.segment_lengths,
            data.segment_starts,
            data.integration_points,
            data.basis_type_index,
            data.basis_active_params,
            data.basis_order_params,
            data.magnus_points,
            data.scale_rotations_array,
            data.epsilons,
            data.num_cells_array,
            data.node_pose,
            data.poses,
        )


@wp.kernel(enable_backward=False)
def packed_gvs_samples_warp_kernel(
    world_data: wp.array[GVSSamplesData], work_items: wp.array[wp.vec3i]
):
    """Evaluate fused GVS poses and inertial Jacobians at runtime samples using packed world data.

    Each selected descriptor contains one world (E = 1). Structure and numerical
    model parameters may differ between worlds. Descriptors may share allocations
    when their values match.

    Launch with ``dim=(len(work_items), 32)`` and ``block_dim=128``.
    Each entry starts a group of 32 independent samples; a bounds check
    skips samples beyond the end of that world.

    Args:
        world_data: Device array of per-world data views, including caller-owned
            outputs and workspaces. Keep every referenced allocation alive.
        work_items: INT32 triples ``(world_index, local_index, 0)``. The local
            index is first sample in a group of 32. The third component is reserved.

    Returns:
        None. Fused outputs are written in place.
    """
    item, lane = wp.tid()
    entry = work_items[item]
    data = world_data[entry[0]]
    sample = entry[1] + lane
    if sample < data.s.shape[1]:
        gvs_samples_at(
            data.strain,
            0,
            sample,
            data.q,
            data.s,
            data.link_local_to_global,
            data.link_global_to_local,
            data.link_basis_rows,
            data.link_reference_z1,
            data.link_reference_z2,
            data.segment_lengths,
            data.segment_starts,
            data.integration_points,
            data.basis_type_index,
            data.basis_active_params,
            data.basis_order_params,
            data.magnus_points,
            data.scale_rotations_array,
            data.epsilons,
            data.num_cells_array,
            data.node_pose,
            data.node_jacobian,
            data.poses,
            data.jacobians,
        )


__all__ += ["packed_gvs_pose_samples_warp_kernel", "packed_gvs_samples_warp_kernel"]


def launch_parameterized_gvs_kinematics(
    q: wp.array2d[wp.float64],
    s: wp.array2d[wp.float64],
    joint_adjoint: wp.array2d[wp.float64],
    joint_tangent: wp.array2d[wp.float64],
    cell_adjoint: wp.array2d[wp.float64],
    cell_tangent_local: wp.array2d[wp.float64],
    base_transform: wp.array2d[wp.float64],
    link_local_to_global: wp.array2d[wp.int32],
    link_global_to_local: wp.array2d[wp.int32],
    link_basis_rows: wp.array2d[wp.int32],
    link_reference_z1: wp.array2d[wp.float64],
    link_reference_z2: wp.array2d[wp.float64],
    segment_lengths: wp.array[wp.float64],
    segment_starts: wp.array[wp.float64],
    integration_points: wp.array2d[wp.float64],
    basis_type_index: wp.array[wp.int32],
    basis_active_params: wp.array2d[wp.float64],
    basis_order_params: wp.array2d[wp.float64],
    magnus_points: wp.array[wp.float64],
    scale_rotations: wp.array[wp.int32],
    epsilons: wp.array[wp.float64],
    num_cells: wp.array[wp.int32],
    block_dim: int,
    angular_scaling: int,
    kinds: wp.array2d[wp.int32],
    coordinates: wp.array3d[wp.int32],
    basis: wp.array3d[wp.int32],
    weights: wp.array3d[wp.float64],
    node_pose: wp.array2d[wp.float64],
    node_jacobian: wp.array2d[wp.float64],
    poses: wp.array4d[wp.float64],
    jacobians: wp.array4d[wp.float64],
):
    """Evaluate general fields using the shared boundary traversal and sample kernels.

    Args:
        q: Configuration coordinates in the ordering expected by this operation.
        s: Backbone abscissa at which to evaluate the requested quantity.
        joint_adjoint: Prepared inverse joint transforms in adjoint representation.
        joint_tangent: Prepared joint body motion subspaces.
        cell_adjoint: Prepared inverse cell transforms in adjoint representation.
        cell_tangent_local: Prepared local cell body motion subspaces.
        base_transform: Base homogeneous transform for each simulation instance.
        link_local_to_global: Padded link-local to active generalized-coordinate map.
        link_global_to_local: Active generalized-coordinate to padded link-local map.
        link_basis_rows: Active strain row for each compact fixed-basis column.
        link_reference_z1: Physical reference strain at first Magnus nodes.
        link_reference_z2: Physical reference strain at second Magnus nodes.
        segment_lengths: Physical length of each segment, in metres.
        segment_starts: Global physical abscissa of each segment base.
        integration_points: Normalized quadrature nodes, including padded endpoints.
        basis_type_index: Per-segment fixed-family integer tags.
        basis_active_params: Static active-component descriptors for fixed families.
        basis_order_params: Static per-component orders for fixed families.
        magnus_points: Two normalized quadrature fractions within each cell.
        scale_rotations: Whether rotational coordinates are normalized by link length.
        epsilons: Numerical tolerances for stable native norm and Lie-group evaluations.
        num_cells: Padded number of cells per segment.
        block_dim: CUDA threads per launch block.
        angular_scaling: Whether angular strain rows use inverse-link-length scaling.
        kinds: Native strain term tags: padding, fixed basis, sigmoid, or Gaussian
            pulse.
        coordinates: Native term-to-local-coordinate index table.
        basis: Fixed-basis specification or native basis descriptors used by the
            operation.
        weights: Quadrature weights or strain-component weights as specified by the
            native operand layout.
        node_pose: Caller-owned workspace for quadrature-node poses.
        node_jacobian: Caller-owned workspace for quadrature-node body Jacobians.
        poses: Caller-owned sampled homogeneous-transform output.
        jacobians: Caller-owned sampled geometric-Jacobian output.

    Returns:
        None. Writes the results into the caller-owned native output arrays.
    """
    _launch_gvs_node_states(
        q,
        joint_adjoint,
        joint_tangent,
        cell_adjoint,
        cell_tangent_local,
        link_global_to_local,
        base_transform,
        num_cells,
        block_dim,
        node_pose,
        node_jacobian,
    )
    data = GVSSamplesData()
    data.strain.kinds, data.strain.coordinates = kinds, coordinates
    data.strain.basis, data.strain.weights = basis, weights
    data.strain.angular_scaling = angular_scaling
    data.strain.mapping = link_local_to_global
    data.strain.global_coordinates = 1
    data.q = q
    data.s = s
    data.link_local_to_global = link_local_to_global
    data.link_global_to_local = link_global_to_local
    data.link_basis_rows = link_basis_rows
    data.link_reference_z1 = link_reference_z1
    data.link_reference_z2 = link_reference_z2
    data.segment_lengths = segment_lengths
    data.segment_starts = segment_starts
    data.integration_points = integration_points
    data.basis_type_index = basis_type_index
    data.basis_active_params = basis_active_params
    data.basis_order_params = basis_order_params
    data.magnus_points = magnus_points
    data.scale_rotations_array = scale_rotations
    data.epsilons = epsilons
    data.num_cells_array = num_cells
    data.node_pose = node_pose
    data.node_jacobian = node_jacobian
    data.poses = poses
    data.jacobians = jacobians
    wp.launch(
        homogeneous_gvs_samples_kernel,
        dim=(q.shape[0], s.shape[1]),
        inputs=[data],
        block_dim=128,
    )


parameterized_gvs_kinematics = wp.jax_callable(
    launch_parameterized_gvs_kinematics, num_outputs=4
)
