# ruff: noqa: UP018
"""Gather fields and scatter results for open trees."""

from typing import Any

import warp as wp

wp.set_module_options({"enable_backward": False})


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
