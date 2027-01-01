"""Gather fixed step inputs and return accelerations across CUDA layouts."""

from typing import Any

import warp as wp

from ....fields import _Field32, _Field64
from ....scheduling.cuda.ranges import locate_work
from ..operands import pack_operand_block


def _make_dynamics_transfer_buffers(field_type: type) -> Any:
    """Bind physical fields in public precision to a double precision step.

    Args:
        field_type: Native parameter descriptor type.

    Returns:
        Warp structure for one layout's input and output arrays.
    """

    @wp.struct
    class DynamicsTransferBuffers:
        """Views of stable stage buffers in local world order.

        Attributes:
            fields: Parameter descriptors refreshed before replay.
            dof_indices: Optional compact frame indices, empty for a complete solve.
            q: Current coordinates.
            v: Current velocities.
            load: Applied generalized force, possibly broadcast.
            config_start: First configuration column in the packed row.
            operands: Destination of the gather.
            result: Accelerations in the mechanical workspace.
            acceleration: Stage destination, empty when consuming the solve in place.
            world_ids: Indices in caller order.
            status: Local diagnostic codes.
        """

        fields: wp.array[field_type]
        dof_indices: wp.array[int]
        q: wp.array2d[wp.float64]
        v: wp.array2d[wp.float64]
        load: wp.array2d[wp.float64]
        config_start: int
        operands: wp.array2d[wp.float64]
        result: wp.array2d[wp.float64]
        acceleration: wp.array2d[wp.float64]
        world_ids: wp.array[int]
        status: wp.array[int]

    return DynamicsTransferBuffers


DynamicsTransferBuffers32 = _make_dynamics_transfer_buffers(_Field32)
DynamicsTransferBuffers64 = _make_dynamics_transfer_buffers(_Field64)


@wp.kernel(enable_backward=False)
def gather_dynamics_inputs_cuda_kernel(
    layout_buffers: wp.array[Any],
    ends: wp.array[int],
    has_load: bool,
    include_fields: bool,
    include_state: bool,
) -> None:
    """Gather independent input blocks across prepared integration layouts.

    Args:
        layout_buffers: Device views of working states, fields and loads.
        ends: Inclusive final input block per layout.
        has_load: Gather supplied forces for a solve or zero them for terms.
        include_fields: Copy the physical parameters of each layout.
        include_state: Copy configuration, velocity and load blocks.

    Returns:
        None. Write a block into its model's packed row.
    """
    index, local = locate_work(ends, wp.tid())
    buffers = layout_buffers[index]
    first = wp.where(include_fields, 0, buffers.fields.shape[0])
    blocks = buffers.fields.shape[0] + wp.where(include_state, 3, 0) - first
    # Full stage velocities use identity indexing for every coordinate.
    pack_operand_block(
        local // blocks,
        first + local % blocks,
        buffers.world_ids,
        buffers.fields,
        buffers.q,
        buffers.v,
        buffers.load,
        has_load,
        False,
        buffers.config_start,
        buffers.dof_indices,
        buffers.v.shape[1],
        buffers.operands,
    )


@wp.kernel(enable_backward=False)
def scatter_accelerations_cuda_kernel(
    layout_buffers: wp.array[Any], ends: wp.array[int], codes: wp.array[int]
) -> None:
    """Restore world diagnostics and hand each solved world to the integrator.

    Args:
        layout_buffers: Device views including the validated stage destinations.
        ends: Inclusive final world index per layout.
        codes: Scratch diagnostics in caller order.

    Returns:
        None. Write each world's acceleration and diagnostic exactly once.
    """
    index, local_world_id = locate_work(ends, wp.tid())
    buffers = layout_buffers[index]
    codes[buffers.world_ids[local_world_id]] = buffers.status[local_world_id]
    for j in range(buffers.acceleration.shape[1]):
        buffers.acceleration[local_world_id, j] = buffers.result[local_world_id, j]


def _make_terms_transfer_buffers(field_type: type, dtype: type) -> Any:
    """Specialize input and output views to the runtime precision.

    Args:
        field_type: Physical field descriptor.
        dtype: Native scalar type.

    Returns:
        Descriptor for one model in a packed terms evaluation.
    """

    @wp.struct
    class TermsTransferBuffers:
        """State, physical descriptors, local terms and public destinations."""

        fields: wp.array[field_type]
        q: wp.array2d[dtype]
        v: wp.array2d[dtype]
        load: wp.array2d[dtype]
        config_start: int
        dof_indices: wp.array[int]
        operands: wp.array2d[wp.float64]
        result: wp.array2d[wp.float64]
        world_ids: wp.array[int]
        status: wp.array[int]
        inertia_matrix: wp.array2d[dtype]
        coriolis_force: wp.array2d[dtype]
        gravity_force: wp.array2d[dtype]
        passive_force: wp.array2d[dtype]

    return TermsTransferBuffers


TermsTransferBuffers32 = _make_terms_transfer_buffers(_Field32, wp.float32)
TermsTransferBuffers64 = _make_terms_transfer_buffers(_Field64, wp.float64)


@wp.kernel(enable_backward=False)
def export_dynamics_terms_cuda_kernel(
    layout_buffers: wp.array[Any], ends: wp.array[int], codes: wp.array[int]
) -> None:
    """Export each scalar after all assembly writers have reported failures.

    Args:
        layout_buffers: Per-model device views.
        ends: Inclusive scalar range limits.
        codes: Scratch codes in caller order.

    Returns:
        None. Mask all fields of failed worlds.
    """
    index, local = locate_work(ends, wp.tid())
    row = layout_buffers[index]
    width = row.result.shape[1]
    world = local // width
    column = local % width
    status = row.status[world]
    if column == 0:
        codes[row.world_ids[world]] = status
    value = type(row.gravity_force[world, 0])(
        wp.where(status == 0, row.result[world, column], wp.float64(wp.nan))
    )
    offset = row.inertia_matrix.shape[1]
    count = row.gravity_force.shape[1]
    if column < offset:
        row.inertia_matrix[world, column] = value
    elif column < offset + count:
        row.coriolis_force[world, column - offset] = value
    elif column < offset + 2 * count:
        row.gravity_force[world, column - offset - count] = value
    else:
        row.passive_force[world, column - offset - 2 * count] = value
