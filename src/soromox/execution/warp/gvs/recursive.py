# ruff: noqa: UP018, SIM102
"""Shared runtime-sized forward/backward virtual-joint dynamics for Warp.

The forward sweep stores body Jacobians, twists, bias accelerations and gravity.
The reverse sweep reuses that storage for composite wrenches and their
acceleration derivatives. Only the current joint's coordinate rows are projected
into the generalized outputs. Cells on a rod accumulate into shared coordinates.
All structural dimensions are runtime inputs, including in packed world batches.
"""

import warp as wp

from soromox.execution.warp.common.floating_base import _spatial_root_jacobian_entry
from soromox.execution.warp.common.se3 import Vec6d, _ad_action
from soromox.execution.warp.common.spatial import (
    _coadjoint_wrench,
    _diagonal_coadjoint_wrench,
)
from soromox.execution.warp.common.spatial_inertia import (
    _diagonal_mass_jacobian_action,
    _diagonal_mass_vector_action,
    _mass_jacobian_action,
    _mass_vector_action,
)

wp.set_module_options({"enable_backward": False})


def validate_history_shapes(joint_adjoint, cell_adjoint, velocity, *history):
    """Reject obsolete native allocations before enqueuing an unsafe launch.

    Uses host shape metadata only, so validation is safe during graph capture.
    Packed kernel callers use the same shape contract for each world descriptor.
    """
    rows = joint_adjoint.shape[0] + cell_adjoint.shape[0] + velocity.shape[0] * 6
    expected = ((rows, velocity.shape[1]), *((rows, 1),) * 3)
    if tuple(array.shape for array in history) != expected:
        raise ValueError(
            "Recursive GVS dynamics requires node-history buffers allocated by "
            "GVSPipelineShapes.chain_outputs() (or its floating variant)."
        )


def make_recursive_chain(diagonal: bool, floating: bool) -> wp.Function:
    """Specialize only root convention and inertia storage, never model sizes."""
    mass_j = _diagonal_mass_jacobian_action if diagonal else _mass_jacobian_action
    mass_v = _diagonal_mass_vector_action if diagonal else _mass_vector_action
    wrench = _diagonal_coadjoint_wrench if diagonal else _coadjoint_wrench

    @wp.func
    def recursive_chain(
        environment: int,
        lane: int,
        joint_adjoint: wp.array2d[wp.float64],
        joint_adjoint_dot: wp.array2d[wp.float64],
        joint_tangent: wp.array2d[wp.float64],
        joint_tangent_dot_qd: wp.array2d[wp.float64],
        joint_velocity: wp.array2d[wp.float64],
        cell_adjoint: wp.array2d[wp.float64],
        cell_tangent_local: wp.array2d[wp.float64],
        cell_link_velocity: wp.array2d[wp.float64],
        cell_step_velocity: wp.array2d[wp.float64],
        cell_tangent_velocity_dot: wp.array2d[wp.float64],
        global_to_local: wp.array2d[wp.int32],
        active_dofs: wp.array[wp.int32],
        base_pose: wp.array2d[wp.float64],
        qd: wp.array2d[wp.float64],
        weighted_masses: wp.array2d[wp.float64],
        gravity_base: wp.array[wp.float64],
        num_cells_array: wp.array[wp.int32],
        lanes_per_block: wp.array[wp.int32],
        jacobian_first: wp.array2d[wp.float64],
        jacobian_dot_qd_first: wp.array2d[wp.float64],
        velocity_first: wp.array2d[wp.float64],
        gravity_first: wp.array2d[wp.float64],
        jacobian_second: wp.array2d[wp.float64],
        jacobian_dot_qd_second: wp.array2d[wp.float64],
        velocity_second: wp.array2d[wp.float64],
        gravity_second: wp.array2d[wp.float64],
        inertia: wp.array3d[wp.float64],
        coriolis_qd: wp.array2d[wp.float64],
        gravity_force: wp.array2d[wp.float64],
    ):
        n = qd.shape[1]
        cells = num_cells_array[0]
        segments = active_dofs.shape[0]
        nodes = segments * (cells + 1)
        mass_points = weighted_masses.shape[0] // segments
        stride = lanes_per_block[0]
        offset = int(0)
        if wp.static(floating):
            offset = 6
        root = environment * (nodes + 1) * 6
        scratch = environment * 6
        barrier = wp.tile_zeros(shape=(1,), dtype=wp.int32, storage="shared")

        entry = lane
        while entry < 6 * n:
            row = entry // n
            column = entry % n
            value = wp.float64(0.0)
            if wp.static(floating):
                if column < 6:
                    value = _spatial_root_jacobian_entry(
                        base_pose, environment, row, column
                    )
            jacobian_first[root + row, column] = value
            entry += stride
        row = lane
        while row < 6:
            velocity = wp.float64(0.0)
            gravity = gravity_base[row]
            if wp.static(floating):
                gravity = wp.float64(0.0)
                for k in range(6):
                    value = _spatial_root_jacobian_entry(base_pose, environment, row, k)
                    velocity += value * qd[environment, k]
                    gravity += value * gravity_base[k]
            velocity_first[root + row, 0] = velocity
            gravity_first[root + row, 0] = gravity
            jacobian_dot_qd_first[root + row, 0] = wp.float64(0.0)
            row += stride
        entry = lane
        while entry < n * n:
            inertia[environment, entry // n, entry % n] = wp.float64(0.0)
            entry += stride
        column = lane
        while column < n:
            coriolis_qd[environment, column] = wp.float64(0.0)
            gravity_force[environment, column] = wp.float64(0.0)
            column += stride
        wp.tile_scatter_masked(barrier, 0, 0, lane == 0)
        if wp.static(floating):
            if lane == 0:
                omega = wp.vec3d(
                    velocity_first[root, 0],
                    velocity_first[root + 1, 0],
                    velocity_first[root + 2, 0],
                )
                linear = wp.vec3d(
                    velocity_first[root + 3, 0],
                    velocity_first[root + 4, 0],
                    velocity_first[root + 5, 0],
                )
                root_bias = -wp.cross(omega, linear)
                for k in range(3):
                    jacobian_dot_qd_first[root + k + 3, 0] = root_bias[k]
        wp.tile_scatter_masked(barrier, 0, 0, lane == 0)

        node = int(0)
        while node < nodes:
            segment = node // (cells + 1)
            cell = node % (cells + 1) - 1
            first_internal = int(0)
            if segment > 0:
                first_internal = active_dofs[segment - 1]
            fixed = bool(False)
            if cell < 0:
                fixed = first_internal == active_dofs[segment]
                if first_internal < active_dofs[segment]:
                    fixed = global_to_local[segment, first_internal] >= 0
            parent = root + node * 6
            current = parent + 6
            joint_row = (environment * segments + segment) * 6
            cell_row = ((environment * segments + segment) * cells + cell) * 6
            width = offset + active_dofs[segment]
            parent_width = width
            if cell < 0:
                parent_width = offset + first_internal
            entry = lane
            while entry < 6 * width:
                row = entry // width
                column = entry % width
                value = wp.float64(0.0)
                if fixed:
                    if column < parent_width:
                        value = jacobian_first[parent + row, column]
                elif column < width:
                    for k in range(6):
                        x = wp.float64(0.0)
                        tangent = wp.float64(0.0)
                        if cell < 0:
                            x = joint_adjoint[joint_row + row, k]
                            if column >= offset:
                                tangent = joint_tangent[joint_row + k, column - offset]
                        else:
                            x = cell_adjoint[cell_row + row, k]
                            if column >= offset:
                                local = global_to_local[segment, column - offset]
                                if local >= 0:
                                    tangent = cell_tangent_local[cell_row + k, local]
                        parent_value = wp.float64(0.0)
                        if column < parent_width:
                            parent_value = jacobian_first[parent + k, column]
                        value += x * (parent_value + tangent)
                jacobian_first[current + row, column] = value
                entry += stride
            # Six threads propagate motion directly, without multiplying J by qd.
            row = lane
            while row < 6:
                velocity = wp.float64(0.0)
                bias = wp.float64(0.0)
                gravity = wp.float64(0.0)
                transported = Vec6d(wp.float64(0.0))
                local_velocity = Vec6d(wp.float64(0.0))
                if fixed:
                    velocity = velocity_first[parent + row, 0]
                    bias = jacobian_dot_qd_first[parent + row, 0]
                    gravity = gravity_first[parent + row, 0]
                else:
                    for k in range(6):
                        if cell < 0:
                            x = joint_adjoint[joint_row + row, k]
                            velocity += x * (
                                velocity_first[parent + k, 0]
                                + joint_velocity[joint_row + k, 0]
                            )
                            bias += x * (
                                jacobian_dot_qd_first[parent + k, 0]
                                + joint_tangent_dot_qd[joint_row + k, 0]
                            )
                            bias += (
                                joint_adjoint_dot[joint_row + row, k]
                                * velocity_first[parent + k, 0]
                            )
                            gravity += x * gravity_first[parent + k, 0]
                        else:
                            x = cell_adjoint[cell_row + row, k]
                            velocity += x * (
                                velocity_first[parent + k, 0]
                                + cell_link_velocity[cell_row + k, 0]
                            )
                            bias += x * (
                                jacobian_dot_qd_first[parent + k, 0]
                                + cell_tangent_velocity_dot[cell_row + k, 0]
                            )
                            gravity += x * gravity_first[parent + k, 0]
                            for j in range(6):
                                transported[k] += (
                                    cell_adjoint[cell_row + k, j]
                                    * velocity_first[parent + j, 0]
                                )
                            local_velocity[k] = cell_step_velocity[cell_row + k, 0]
                    if cell >= 0:
                        bracket = _ad_action(local_velocity, transported)
                        bias -= bracket[row]
                velocity_first[current + row, 0] = velocity
                jacobian_dot_qd_first[current + row, 0] = bias
                gravity_first[current + row, 0] = gravity
                row += stride
            wp.tile_scatter_masked(barrier, 0, 0, lane == 0)
            node += 1

        # Reverse sweep: own inertia action plus the already transported child.
        node = nodes - 1
        while node >= 0:
            segment = node // (cells + 1)
            cell = node % (cells + 1) - 1
            first_internal = int(0)
            if segment > 0:
                first_internal = active_dofs[segment - 1]
            fixed = bool(False)
            if cell < 0:
                fixed = first_internal == active_dofs[segment]
                if first_internal < active_dofs[segment]:
                    fixed = global_to_local[segment, first_internal] >= 0
            current = root + (node + 1) * 6
            child = current + 6
            joint_row = (environment * segments + segment) * 6
            cell_row = ((environment * segments + segment) * cells + cell) * 6
            item = segment * mass_points + cell
            has_mass = cell >= 0 and cell < mass_points
            entry = lane
            while entry < 6 * n:
                row = entry // n
                column = entry % n
                value = wp.float64(0.0)
                if has_mass and column < offset + active_dofs[segment]:
                    value = mass_j(
                        weighted_masses,
                        item,
                        row,
                        jacobian_first,
                        jacobian_first,
                        True,
                        current,
                        column,
                    )
                if node + 1 < nodes:
                    value += jacobian_first[child + row, column]
                jacobian_second[scratch + row, column] = value
                entry += stride
            if lane == 0:
                own_force = Vec6d(wp.float64(0.0))
                if has_mass:
                    own_force = wrench(
                        velocity_first,
                        velocity_first,
                        jacobian_dot_qd_first,
                        jacobian_dot_qd_first,
                        True,
                        current,
                        weighted_masses,
                        item,
                    )
                for row in range(6):
                    gravity = wp.float64(0.0)
                    if has_mass:
                        gravity = -mass_v(
                            weighted_masses,
                            item,
                            row,
                            gravity_first,
                            gravity_first,
                            True,
                            current,
                        )
                    if node + 1 < nodes:
                        own_force[row] += jacobian_dot_qd_first[child + row, 0]
                        gravity += gravity_first[child + row, 0]
                    jacobian_dot_qd_second[scratch + row, 0] = own_force[row]
                    gravity_second[scratch + row, 0] = gravity
            wp.tile_scatter_masked(barrier, 0, 0, lane == 0)
            # X.T transports all composite columns to the parent frame.
            entry = lane
            while entry < 6 * n:
                row = entry // n
                column = entry % n
                value = wp.float64(0.0)
                if fixed:
                    value = jacobian_second[scratch + row, column]
                else:
                    for k in range(6):
                        x = wp.float64(0.0)
                        if cell < 0:
                            x = joint_adjoint[joint_row + k, row]
                        else:
                            x = cell_adjoint[cell_row + k, row]
                        value += x * jacobian_second[scratch + k, column]
                jacobian_first[current + row, column] = value
                entry += stride
            row = lane
            while row < 6:
                force = wp.float64(0.0)
                gravity = wp.float64(0.0)
                if fixed:
                    force = jacobian_dot_qd_second[scratch + row, 0]
                    gravity = gravity_second[scratch + row, 0]
                else:
                    for k in range(6):
                        x = wp.float64(0.0)
                        if cell < 0:
                            x = joint_adjoint[joint_row + k, row]
                        else:
                            x = cell_adjoint[cell_row + k, row]
                        force += x * jacobian_dot_qd_second[scratch + k, 0]
                        gravity += x * gravity_second[scratch + k, 0]
                jacobian_dot_qd_first[current + row, 0] = force
                gravity_first[current + row, 0] = gravity
                row += stride
            wp.tile_scatter_masked(barrier, 0, 0, lane == 0)
            start = int(0)
            if segment > 0:
                start = active_dofs[segment - 1]
            count = active_dofs[segment] - start
            if fixed:
                count = 0
            entry = lane
            while entry < count * (n + 2):
                internal = start + entry // (n + 2)
                column = entry % (n + 2)
                local = global_to_local[segment, internal]
                if (cell < 0 and local < 0) or (cell >= 0 and local >= 0):
                    value = wp.float64(0.0)
                    for k in range(6):
                        tangent = wp.float64(0.0)
                        if cell < 0:
                            tangent = joint_tangent[joint_row + k, internal]
                        else:
                            tangent = cell_tangent_local[cell_row + k, local]
                        composite = wp.float64(0.0)
                        if column < n:
                            composite = jacobian_first[current + k, column]
                        elif column == n:
                            composite = jacobian_dot_qd_first[current + k, 0]
                        else:
                            composite = gravity_first[current + k, 0]
                        value += tangent * composite
                    if column < n:
                        inertia[environment, offset + internal, column] += value
                    elif column == n:
                        coriolis_qd[environment, offset + internal] += value
                    else:
                        gravity_force[environment, offset + internal] += value
                entry += stride
            wp.tile_scatter_masked(barrier, 0, 0, lane == 0)
            node -= 1
        if wp.static(floating):
            entry = lane
            while entry < 6 * (n + 2):
                row = entry // (n + 2)
                column = entry % (n + 2)
                value = wp.float64(0.0)
                for k in range(6):
                    composite = wp.float64(0.0)
                    if column < n:
                        composite = jacobian_first[root + 6 + k, column]
                    elif column == n:
                        composite = jacobian_dot_qd_first[root + 6 + k, 0]
                    else:
                        composite = gravity_first[root + 6 + k, 0]
                    value += (
                        _spatial_root_jacobian_entry(base_pose, environment, k, row)
                        * composite
                    )
                if column < n:
                    inertia[environment, row, column] = value
                elif column == n:
                    coriolis_qd[environment, row] = value
                else:
                    gravity_force[environment, row] = value
                entry += stride

    return recursive_chain
