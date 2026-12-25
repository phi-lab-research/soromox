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


def unsupported(model: object, name: str) -> str:
    """Report operations awaiting a backend implementation.

    Args:
        model: Built mechanism.
        name: Requested operation.

    Returns:
        Reason the operation cannot be bound.
    """
    return "operation unavailable"


def status(run: ModelRuntime) -> WarpStatus:
    """Create cleared device diagnostics.

    Args:
        run: Owning runtime.

    Returns:
        Mutable status in world order.
    """
    return allocate(run.num_worlds, run.device)


def array(run: ModelRuntime, value: Any) -> wp.array:
    """Upload numeric defaults to Warp.

    Args:
        run: Bound runtime.
        value: Host scalar or array.

    Returns:
        Owned native array.
    """
    return wp.array(
        np.atleast_1d(value), dtype=getattr(wp, run.dtype), device=run.device, copy=True
    )


def validate(run: ModelRuntime, value: Any, name: str) -> None:
    """Validate the complete native storage contract.

    Args:
        run: Owning runtime.
        value: Array to validate.
        name: Field name for diagnostics.
    """
    if not isinstance(value, wp.array) or value.dtype != getattr(wp, run.dtype):
        raise TypeError(f"{name}: expected Warp {run.dtype}")
    if value.device != run.device or not value.is_contiguous:
        raise ValueError(f"{name}: expected contiguous storage on {run.device}")


def import_array(run: ModelRuntime, value: Any, copy: bool) -> wp.array:
    """Accept DLPack or Warp producers at an explicit host boundary.

    Args:
        run: Receiving runtime.
        value: Array producer.
        copy: Copy to independent storage or require a zero-copy view.

    Returns:
        Owned array or retained producer alias.
    """
    if run.device.is_capturing:
        raise RuntimeError("Import arrays before capture")
    if not isinstance(value, wp.array):
        if not hasattr(value, "__dlpack__"):
            raise TypeError("Expected an array with DLPack support")
        value = wp.from_dlpack(value)
    if copy:
        value = wp.clone(value.contiguous(), device=run.device)
    validate(run, value, "import")
    return value


@wp.kernel
def _copy_fields(
    source: wp.array[Any],
    rows: wp.array[wp.int32],
    cols: wp.array[wp.int32],
    source_width: int,
    target_width: int,
    shared: bool,
    scatter: bool,
    target: wp.array[Any],
):
    """Apply a rectangular selection or its inverse without a host read."""
    i, j = wp.tid()
    r = i
    c = j
    if rows.shape[0] > 0:
        r = rows[i]
    if cols.shape[0] > 0:
        c = cols[j]
    if scatter:
        target[r * target_width + c] = source[wp.where(shared, 0, i) * source_width + j]
    else:
        target[i * target_width + j] = source[wp.where(shared, 0, r) * source_width + c]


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
    indices = [
        wp.array(
            np.asarray(x if x is not None else (), dtype=np.int32), device=source.device
        )
        for x in (rows, cols)
    ]
    shape = (len(rows) if rows is not None else target.shape[0], sw if scatter else tw)
    wp.launch(
        _copy_fields,
        dim=shape,
        inputs=[source.flatten(), *indices, sw, tw, source.shape[0] == 1, scatter],
        outputs=[target.flatten()],
        device=source.device,
    )


def broadcast(value: wp.array, count: int) -> wp.array:
    """Expand shared rows on device.

    Args:
        value: Source buffer.
        count: Required number of rows.

    Returns:
        Native array with count rows.
    """
    if value.shape[0] == count:
        return value
    if value.shape[0] != 1:
        raise ValueError("Only a singleton world axis broadcasts")
    result = wp.empty((count, *value.shape[1:]), dtype=value.dtype, device=value.device)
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
    count = len(rows) if rows is not None else source.shape[0]
    tail = source.shape[1:] if cols is None else (len(cols),)
    target = wp.empty((count, *tail), dtype=source.dtype, device=source.device)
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
    count = max(x.shape[0] for x in values)
    tail = (
        (len(values), *values[0].shape[1:])
        if mode == "stack"
        else (sum(x.shape[1] for x in values),)
    )
    result = wp.empty((count, *tail), dtype=values[0].dtype, device=values[0].device)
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
    count: int,
    rows: tuple | None,
    cols: tuple | None,
    mutable: bool,
    state: bool,
) -> wp.array:
    """Update the specified rectangular block.

    Args:
        source: Existing buffer.
        value: New rows.
        count: Number of model instances.
        rows: Selected local rows.
        cols: Selected columns.
        mutable: Preserve the destination address.
        state: Expand singleton state inputs.

    Returns:
        Updated native array.
    """
    if not mutable and rows is None and cols is None:
        return (
            broadcast(value, count)
            if state and value.shape[0] != count
            else wp.clone(value)
        )
    target = source if mutable else broadcast(wp.clone(source), count)
    if source.ptr == value.ptr:
        value = wp.clone(value)
    _copy(value, target, rows, cols, scatter=True)
    return target
