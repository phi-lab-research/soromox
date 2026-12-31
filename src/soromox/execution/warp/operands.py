"""Warp device and operand bindings."""

from math import prod
from typing import Any

import numpy as np
import warp as wp

from ..runtime import ModelRuntime
from .status import WarpStatus, allocate


def select_device(device: str | None, dtype: str) -> object:
    """Resolve the device for native Warp buffers.

    Args:
        device: Warp device name or default.
        dtype: Requested precision.

    Returns:
        Selected Warp device.
    """
    return wp.get_device(device)


def status(runtime: ModelRuntime) -> WarpStatus:
    """Create cleared device diagnostics.

    Args:
        runtime: Owning runtime.

    Returns:
        Mutable status in world order.
    """
    return allocate(
        runtime.num_worlds,
        runtime.device,
        world_ids=getattr(runtime, "_world_ids", None),
    )


def array(runtime: ModelRuntime, value: Any) -> wp.array:
    """Upload numeric defaults to Warp.

    Args:
        runtime: Bound runtime.
        value: Host scalar or array.

    Returns:
        Owned native array.
    """
    return wp.array(
        np.atleast_1d(value),
        dtype=getattr(wp, runtime.dtype),
        device=runtime.device,
        copy=True,
    )


def can_read_on_host(value: wp.array) -> bool:
    """Check whether a numerical result can be inspected by Python.

    Args:
        value: Warp result of a backend operation.

    Returns:
        False during graph capture, when the recorded work has yet to run.
    """
    return not value.device.is_capturing


def validate(
    runtime: ModelRuntime, value: Any, name: str, *, dtype: Any = None
) -> None:
    """Validate the complete native storage contract.

    Args:
        runtime: Owning runtime.
        value: Array to validate.
        name: Field name for diagnostics.
        dtype: Required storage type for a working buffer. Defaults to runtime precision.
    """
    expected = getattr(wp, runtime.dtype) if dtype is None else dtype
    if not isinstance(value, wp.array) or value.dtype != expected:
        raise TypeError(f"{name}: expected Warp {expected.__name__}")
    if value.device != runtime.device or not value.is_contiguous:
        raise ValueError(f"{name}: expected contiguous storage on {runtime.device}")


def import_array(runtime: ModelRuntime, value: Any, copy: bool) -> wp.array:
    """Accept DLPack or Warp producers at an explicit host boundary.

    Args:
        runtime: Receiving runtime.
        value: Array producer.
        copy: Copy to independent storage or require a zero-copy view.

    Returns:
        Owned array or retained producer alias.
    """
    if runtime.device.is_capturing:
        raise RuntimeError("Import arrays before capture")
    if not isinstance(value, wp.array):
        if not hasattr(value, "__dlpack__"):
            raise TypeError("Expected an array with DLPack support")
        value = wp.from_dlpack(value)
    if copy:
        value = wp.clone(value.contiguous(), device=runtime.device)
    validate(runtime, value, "import")
    return value


@wp.kernel
def _copy_fields_kernel(
    source: wp.array[Any],
    rows: wp.array[wp.int32],
    cols: wp.array[wp.int32],
    source_width: int,
    target_width: int,
    is_shared: bool,
    scatter: bool,
    target: wp.array[Any],
) -> None:
    """Apply a rectangular selection or its inverse without a host read.

    Args:
        source: Flattened source array.
        rows: Selected world rows or an empty array for all rows.
        cols: Selected columns or an empty array for all columns.
        source_width: Scalars per source row.
        target_width: Scalars per destination row.
        is_shared: Read the first source row for every world.
        scatter: Apply indices to the destination when true, otherwise to the source.
        target: Flattened destination array.

    Returns:
        None. Copy the selected entries into the destination.
    """
    local_world_id, column_index = wp.tid()
    selected_row = local_world_id
    selected_column = column_index
    if rows.shape[0] > 0:
        selected_row = rows[local_world_id]
    if cols.shape[0] > 0:
        selected_column = cols[column_index]
    if scatter:
        target[selected_row * target_width + selected_column] = source[
            wp.where(is_shared, 0, local_world_id) * source_width + column_index
        ]
    else:
        target[local_world_id * target_width + column_index] = source[
            wp.where(is_shared, 0, selected_row) * source_width + selected_column
        ]


def _copy(
    source: wp.array,
    target: wp.array,
    rows: tuple | None = None,
    cols: tuple | None = None,
    scatter: bool = False,
) -> None:
    """Transfer selected rows and columns between two native buffers."""
    if not target.size or not source.size:
        return
    if rows is None and cols is None and source.shape == target.shape:
        wp.copy(target, source)
        return
    sw, tw = prod(source.shape[1:]), prod(target.shape[1:])
    indices: list[wp.array] = [
        wp.array(
            np.asarray(x if x is not None else (), dtype=np.int32), device=source.device
        )
        for x in (rows, cols)
    ]
    shape = (len(rows) if rows is not None else target.shape[0], sw if scatter else tw)
    wp.launch(
        _copy_fields_kernel,
        dim=shape,
        inputs=[source.flatten(), *indices, sw, tw, source.shape[0] == 1, scatter],
        outputs=[target.flatten()],
        device=source.device,
    )


def broadcast(value: wp.array, num_worlds: int) -> wp.array:
    """Expand shared rows on device.

    Args:
        value: Source buffer.
        num_worlds: Required number of rows.

    Returns:
        Native array with num_worlds rows.
    """
    if value.shape[0] == num_worlds:
        return value
    if value.shape[0] != 1:
        raise ValueError("Only a singleton world axis broadcasts")
    result = wp.empty(
        (num_worlds, *value.shape[1:]), dtype=value.dtype, device=value.device
    )
    _copy(value, result)
    return result


def gather(source: wp.array, rows: tuple | None, cols: tuple | None) -> wp.array:
    """Select a rectangular block on device.

    Args:
        source: Full storage.
        rows: Local row IDs or all.
        cols: Ordered vector columns or all.

    Returns:
        Direct source or gathered buffer.
    """
    if rows is None and cols is None:
        return source
    num_worlds = len(rows) if rows is not None else source.shape[0]
    tail = source.shape[1:] if cols is None else (len(cols),)
    target = wp.empty((num_worlds, *tail), dtype=source.dtype, device=source.device)
    _copy(source, target, rows, cols)
    return target


def combine(values: list, mode: str) -> wp.array:
    """Pack parameter or command columns in caller order.

    Args:
        values: One input array per entity.
        mode: Stack or concatenate.

    Returns:
        Packed operand.
    """
    num_worlds = max(x.shape[0] for x in values)
    tail = (
        (len(values), *values[0].shape[1:])
        if mode == "stack"
        else (sum(x.shape[1] for x in values),)
    )
    result = wp.empty(
        (num_worlds, *tail), dtype=values[0].dtype, device=values[0].device
    )
    start = 0
    for x in values:
        end = start + prod(x.shape[1:])
        _copy(x, result, cols=tuple(range(start, end)), scatter=True)
        start = end
    return result


def extract(value: wp.array, start: int, shape: tuple) -> wp.array:
    """Extract one entity field from a packed batch.

    Args:
        value: World-major array.
        start: Flat offset per row.
        shape: Output field dimensions.

    Returns:
        Contiguous field.
    """
    result = wp.empty((value.shape[0], *shape), dtype=value.dtype, device=value.device)
    _copy(value, result, cols=tuple(range(start, start + prod(shape))))
    return result


def update(
    source: wp.array,
    value: wp.array,
    num_worlds: int,
    rows: tuple | None,
    cols: tuple | None,
    is_mutable: bool,
    is_state: bool,
) -> wp.array:
    """Update the specified rectangular block.

    Args:
        source: Existing buffer.
        value: New rows.
        num_worlds: Number of model instances.
        rows: Selected local rows.
        cols: Selected columns.
        is_mutable: Preserve the destination address.
        is_state: Expand singleton state inputs.

    Returns:
        Updated native array.
    """
    if not is_mutable and rows is None and cols is None:
        return (
            broadcast(value, num_worlds)
            if is_state and value.shape[0] != num_worlds
            else wp.clone(value)
        )
    target = source if is_mutable else broadcast(wp.clone(source), num_worlds)
    if source.ptr == value.ptr:
        value = wp.clone(value)
    _copy(value, target, rows, cols, scatter=True)
    return target
