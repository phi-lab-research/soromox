# ruff: noqa: UP018, SIM102
"""Runtime-sized virtual-joint sweeps with independent spatial columns.

Each lane owns a complete mass derivative or force column. Its six-vector
stays in registers during each sweep, so no inter-lane communication or node
barriers are needed. The history stores only each node's inertia action.
Structural dimensions remain runtime inputs, including packed world batches.
"""

import warp as wp

from soromox.execution.warp.common.floating_base import _spatial_root_jacobian_entry
from soromox.execution.warp.common.se3 import Vec6d, _ad_action

wp.set_module_options({"enable_backward": False})


def split_chain_for_shape(num_environments: int, num_dofs: int) -> bool:
    """Select split mass/force kernels for large homogeneous CUDA batches.

    Smaller batches favor one launch. This conservative cutoff was measured
    on the RTX 5090; both kernels remain runtime-sized.
    """
    return num_environments >= 1024 and num_dofs >= 128


@wp.func
def _motion_action(matrix: wp.array2d[wp.float64], base: int, value: Vec6d) -> Vec6d:
    # SE(3) adjoints (and their time derivatives) have blocks [R, 0; P, R].
    result = Vec6d()
    for row in range(3):
        for k in range(3):
            result[row] += matrix[base + row, k] * value[k]
            result[row + 3] += matrix[base + row + 3, k] * value[k]
            result[row + 3] += matrix[base + row, k] * value[k + 3]
    return result


@wp.func
def _force_action(matrix: wp.array2d[wp.float64], base: int, value: Vec6d) -> Vec6d:
    result = Vec6d()
    for row in range(3):
        for k in range(3):
            result[row] += matrix[base + k, row] * value[k]
            result[row] += matrix[base + k + 3, row] * value[k + 3]
            result[row + 3] += matrix[base + k, row] * value[k + 3]
    return result


@wp.func
def _column_vector(values: wp.array2d[wp.float64], row: int, column: int) -> Vec6d:
    result = Vec6d()
    for k in range(6):
        result[k] = values[row + k, column]
    return result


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


def make_recursive_chain(
    diagonal: bool, floating: bool, columns: str = "all", homogeneous: bool = False
) -> wp.Function:
    """Specialize root, inertia, column work and batch layout, never model sizes."""
    if columns not in ("all", "mass", "forces"):
        raise ValueError(f"Unknown recursive column set: {columns}")

    @wp.func
    def mass_action(masses: wp.array2d[wp.float64], item: int, value: Vec6d) -> Vec6d:
        result = Vec6d()
        for row in range(6):
            if wp.static(diagonal):
                result[row] = masses[item, row] * value[row]
            else:
                # Packed/native generic entry points also accept diagonal storage.
                if masses.shape[1] == 6:
                    result[row] = masses[item, row] * value[row]
                else:
                    for k in range(6):
                        result[row] += masses[item, row * 6 + k] * value[k]
        return result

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

        # A column owns its output entries and history. Striding also supports
        # native CPU execution with one lane and systems wider than a block.
        slot = lane
        padding = int(0)
        end_slot = n + 2
        if wp.static(columns == "mass"):
            end_slot = n
        elif wp.static(columns == "forces"):
            end_slot = 2
        elif wp.static(homogeneous):
            # Small batches can use spare lanes to isolate the force branches.
            # Packed descriptors expose only one world's array size, so they
            # must not infer the launch's batch size from qd.shape[0].
            if stride >= n + 32 and qd.shape[0] <= 64:
                padding = 30
                end_slot += padding
        while slot < end_slot:
            column = slot
            if wp.static(columns == "forces"):
                column = n + slot
            elif padding > 0:
                # Forces occupy lanes 0/1; mass columns start at lane 32.
                if slot < 2:
                    column = n + slot
                elif slot < 32:
                    slot += stride
                    continue
                else:
                    column = slot - 32
            motion = Vec6d()
            velocity = Vec6d()
            for row in range(n):
                if wp.static(columns == "mass") or (
                    wp.static(columns == "all") and column < n
                ):
                    if row <= column:
                        inertia[environment, row, column] = wp.float64(0.0)
                elif wp.static(columns != "mass") and column == n:
                    coriolis_qd[environment, row] = wp.float64(0.0)
                else:
                    gravity_force[environment, row] = wp.float64(0.0)
            if wp.static(floating):
                for row in range(6):
                    if column < 6:
                        motion[row] = _spatial_root_jacobian_entry(
                            base_pose, environment, row, column
                        )
                    elif wp.static(columns != "mass") and column == n:
                        for k in range(6):
                            velocity[row] += (
                                _spatial_root_jacobian_entry(
                                    base_pose, environment, row, k
                                )
                                * qd[environment, k]
                            )
                    elif wp.static(columns != "mass") and column == n + 1:
                        for k in range(6):
                            motion[row] += (
                                _spatial_root_jacobian_entry(
                                    base_pose, environment, row, k
                                )
                                * gravity_base[k]
                            )
                if wp.static(columns != "mass") and column == n:
                    omega = wp.vec3d(velocity[0], velocity[1], velocity[2])
                    linear = wp.vec3d(velocity[3], velocity[4], velocity[5])
                    root_bias = -wp.cross(omega, linear)
                    for k in range(3):
                        motion[k + 3] = root_bias[k]
            else:
                if wp.static(columns != "mass") and column == n + 1:
                    for k in range(6):
                        motion[k] = gravity_base[k]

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
                if fixed:
                    node += 1
                    continue
                if wp.static(diagonal):
                    if node == nodes - 1 and cell >= mass_points:
                        break
                current = root + (node + 1) * 6
                joint_row = (environment * segments + segment) * 6
                cell_row = ((environment * segments + segment) * cells + cell) * 6
                if not fixed:
                    if wp.static(columns == "mass") or (
                        wp.static(columns == "all") and column < n
                    ):
                        if column < offset + active_dofs[segment]:
                            tangent = Vec6d()
                            if column >= offset:
                                internal = column - offset
                                if cell < 0:
                                    tangent = _column_vector(
                                        joint_tangent, joint_row, internal
                                    )
                                else:
                                    local = global_to_local[segment, internal]
                                    if local >= 0:
                                        tangent = _column_vector(
                                            cell_tangent_local, cell_row, local
                                        )
                            if cell < 0:
                                motion = _motion_action(
                                    joint_adjoint, joint_row, motion + tangent
                                )
                            else:
                                motion = _motion_action(
                                    cell_adjoint, cell_row, motion + tangent
                                )
                    elif wp.static(columns != "mass") and column == n:
                        if cell < 0:
                            motion = _motion_action(
                                joint_adjoint,
                                joint_row,
                                motion
                                + _column_vector(joint_tangent_dot_qd, joint_row, 0),
                            ) + _motion_action(joint_adjoint_dot, joint_row, velocity)
                            velocity = _motion_action(
                                joint_adjoint,
                                joint_row,
                                velocity + _column_vector(joint_velocity, joint_row, 0),
                            )
                        else:
                            transported = _motion_action(
                                cell_adjoint, cell_row, velocity
                            )
                            motion = _motion_action(
                                cell_adjoint,
                                cell_row,
                                motion
                                + _column_vector(
                                    cell_tangent_velocity_dot, cell_row, 0
                                ),
                            ) - _ad_action(
                                _column_vector(cell_step_velocity, cell_row, 0),
                                transported,
                            )
                            velocity = transported + _motion_action(
                                cell_adjoint,
                                cell_row,
                                _column_vector(cell_link_velocity, cell_row, 0),
                            )
                    else:
                        if cell < 0:
                            motion = _motion_action(joint_adjoint, joint_row, motion)
                        else:
                            motion = _motion_action(cell_adjoint, cell_row, motion)
                own = Vec6d()
                if cell >= 0 and cell < mass_points:
                    item = segment * mass_points + cell
                    own = mass_action(weighted_masses, item, motion)
                    if wp.static(columns != "mass") and column == n:
                        momentum = mass_action(weighted_masses, item, velocity)
                        omega = wp.vec3d(velocity[0], velocity[1], velocity[2])
                        linear = wp.vec3d(velocity[3], velocity[4], velocity[5])
                        angular_momentum = wp.vec3d(
                            momentum[0], momentum[1], momentum[2]
                        )
                        linear_momentum = wp.vec3d(
                            momentum[3], momentum[4], momentum[5]
                        )
                        moment = wp.cross(omega, angular_momentum) + wp.cross(
                            linear, linear_momentum
                        )
                        force = wp.cross(omega, linear_momentum)
                        for k in range(3):
                            own[k] += moment[k]
                            own[k + 3] += force[k]
                    elif wp.static(columns != "mass") and column == n + 1:
                        own = -own
                for k in range(6):
                    if wp.static(columns == "mass") or (
                        wp.static(columns == "all") and column < n
                    ):
                        jacobian_first[current + k, column] = own[k]
                    elif wp.static(columns != "mass") and column == n:
                        jacobian_dot_qd_first[current + k, 0] = own[k]
                    else:
                        gravity_first[current + k, 0] = own[k]
                node += 1

            composite = Vec6d()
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
                if fixed:
                    node -= 1
                    continue
                if wp.static(diagonal):
                    if node == nodes - 1 and cell >= mass_points:
                        node -= 1
                        continue
                current = root + (node + 1) * 6
                joint_row = (environment * segments + segment) * 6
                cell_row = ((environment * segments + segment) * cells + cell) * 6
                if wp.static(columns == "mass") or (
                    wp.static(columns == "all") and column < n
                ):
                    composite += _column_vector(jacobian_first, current, column)
                elif wp.static(columns != "mass") and column == n:
                    composite += _column_vector(jacobian_dot_qd_first, current, 0)
                else:
                    composite += _column_vector(gravity_first, current, 0)
                if not fixed:
                    if cell < 0:
                        composite = _force_action(joint_adjoint, joint_row, composite)
                    else:
                        composite = _force_action(cell_adjoint, cell_row, composite)
                    internal = first_internal
                    end = active_dofs[segment]
                    if wp.static(columns == "mass") or (
                        wp.static(columns == "all") and column < n
                    ):
                        end = wp.min(end, column - offset + 1)
                    while internal < end:
                        local = global_to_local[segment, internal]
                        tangent = Vec6d()
                        if cell < 0 and local < 0:
                            tangent = _column_vector(joint_tangent, joint_row, internal)
                        elif cell >= 0 and local >= 0:
                            tangent = _column_vector(
                                cell_tangent_local, cell_row, local
                            )
                        value = wp.dot(tangent, composite)
                        if wp.static(columns == "mass") or (
                            wp.static(columns == "all") and column < n
                        ):
                            inertia[environment, offset + internal, column] += value
                        elif wp.static(columns != "mass") and column == n:
                            coriolis_qd[environment, offset + internal] += value
                        else:
                            gravity_force[environment, offset + internal] += value
                        internal += 1
                node -= 1
            if wp.static(floating):
                for row in range(6):
                    if column < n and row > column:
                        continue
                    value = wp.float64(0.0)
                    for k in range(6):
                        value += (
                            _spatial_root_jacobian_entry(base_pose, environment, k, row)
                            * composite[k]
                        )
                    if wp.static(columns == "mass") or (
                        wp.static(columns == "all") and column < n
                    ):
                        inertia[environment, row, column] = value
                    elif wp.static(columns != "mass") and column == n:
                        coriolis_qd[environment, row] = value
                    else:
                        gravity_force[environment, row] = value
            if wp.static(columns == "mass") or (
                wp.static(columns == "all") and column < n
            ):
                # Only this column writes either half of these symmetric entries.
                for row in range(column):
                    inertia[environment, column, row] = inertia[
                        environment, row, column
                    ]
            slot += stride

    return recursive_chain
