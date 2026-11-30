# ruff: noqa: UP018
"""Parallel generalized-coordinate projection of recursive spatial wrenches."""

import warp as wp

from soromox.execution.warp.common.floating_base import _spatial_root_jacobian_entry
from soromox.execution.warp.gvs.recursive import _column_vector


def make_projection_kernel(data_type, floating: bool) -> wp.Kernel:
    """Project saved composite wrenches, with one thread per output entry.

    Launch over ``(E, D * (D + 1) // 2 + 2 * D)`` after the deferred spatial
    sweep. Each mass entry owns its symmetric counterpart. Force entries
    follow the mass triangle, keeping their branches together within warps.
    The launch uses existing history storage and ignores legacy index arrays.
    """

    @wp.kernel(enable_backward=False, module="unique")
    def project(data: data_type):
        environment, item = wp.tid()
        n = data.inertia.shape[1]
        pairs = n * (n + 1) // 2
        row = int(0)
        column = int(0)
        if item < pairs:
            # Column-major triangular indexing without legacy index arrays.
            column = int(
                wp.sqrt(wp.float64(2.0) * wp.float64(item) + wp.float64(0.25))
                - wp.float64(0.5)
            )
            row = item - column * (column + 1) // 2
        else:
            row = (item - pairs) % n
            column = n + (item - pairs) // n
        offset = int(0)
        if wp.static(floating):
            offset = 6
        cells = data.num_cells_array[0]
        segments = data.active_dofs.shape[0]
        nodes = segments * (cells + 1)
        root = environment * (nodes + 1) * 6
        value = wp.float64(0.0)
        if row < offset:
            for k in range(6):
                component = wp.float64(0.0)
                if column < n:
                    component = data.jacobian_first[root + k, column]
                elif column == n:
                    component = data.jacobian_dot_qd_first[root + k, 0]
                else:
                    component = data.gravity_first[root + k, 0]
                if wp.static(floating):
                    value += (
                        _spatial_root_jacobian_entry(
                            data.base_pose, environment, k, row
                        )
                        * component
                    )
        else:
            internal = row - offset
            segment = int(0)
            while internal >= data.active_dofs[segment]:
                segment += 1
            local = data.global_to_local[segment, internal]
            first = segment * (cells + 1)
            if local < 0:
                current = root + (first + 1) * 6
                tangent = _column_vector(
                    data.joint_tangent, (environment * segments + segment) * 6, internal
                )
                if column < n:
                    value = wp.dot(
                        tangent, _column_vector(data.jacobian_first, current, column)
                    )
                elif column == n:
                    value = wp.dot(
                        tangent, _column_vector(data.jacobian_dot_qd_first, current, 0)
                    )
                else:
                    value = wp.dot(
                        tangent, _column_vector(data.gravity_first, current, 0)
                    )
            else:
                mass_points = data.weighted_masses.shape[0] // segments
                # Match the sweep's summation order. The terminal massless
                # cell has no composite wrench and may have unwritten scratch.
                cell = cells - 1
                while cell >= 0:
                    if segment == segments - 1 and cell >= mass_points:
                        cell -= 1
                        continue
                    current = root + (first + cell + 2) * 6
                    tangent = _column_vector(
                        data.cell_tangent_local,
                        ((environment * segments + segment) * cells + cell) * 6,
                        local,
                    )
                    if column < n:
                        value += wp.dot(
                            tangent,
                            _column_vector(data.jacobian_first, current, column),
                        )
                    elif column == n:
                        value += wp.dot(
                            tangent,
                            _column_vector(data.jacobian_dot_qd_first, current, 0),
                        )
                    else:
                        value += wp.dot(
                            tangent, _column_vector(data.gravity_first, current, 0)
                        )
                    cell -= 1
        if column < n:
            data.inertia[environment, row, column] = value
            data.inertia[environment, column, row] = value
        elif column == n:
            data.coriolis_qd[environment, row] = value
        else:
            data.gravity_force[environment, row] = value

    return project
