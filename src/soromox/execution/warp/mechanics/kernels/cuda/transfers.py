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
    layout_buffers: wp.array[Any], ends: wp.array[int]
) -> None:
    """Gather independent input blocks across prepared integration layouts.

    Args:
        layout_buffers: Device views of working states, fields and loads.
        ends: Inclusive final input block per layout.

    Returns:
        None. Write a block into its model's packed row.
    """
    index, local = locate_work(ends, wp.tid())
    buffers = layout_buffers[index]
    blocks = buffers.fields.shape[0] + 3
    # Full stage velocities use identity indexing for every coordinate.
    pack_operand_block(
        local // blocks,
        local % blocks,
        buffers.world_ids,
        buffers.fields,
        buffers.q,
        buffers.v,
        buffers.load,
        True,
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
