"""Native descriptors for heterogeneous fields of a single model group."""

from collections.abc import Callable
from functools import lru_cache
from math import prod

import numpy as np
import warp as wp

from ..arrays import Data
from ..runtime import ModelRuntime


@wp.struct
class _Field32:
    """View of a single precision input with one or many world rows."""

    start: int
    """First scalar in the packed row."""
    width: int
    """Number of scalars per world."""
    values: wp.array[wp.float32]


@wp.struct
class _Field64:
    """View of a double precision input with one or many world rows."""

    start: int
    """First scalar in the packed row."""
    width: int
    """Number of scalars per world."""
    values: wp.array[wp.float64]


def bind_fields(runtime: ModelRuntime, keys: tuple[tuple, ...]) -> Callable:
    """Cache the device view table while its source buffers remain bound.

    Args:
        runtime: Device and precision.
        keys: Fields in the order expected by the kernel.

    Returns:
        Accessor that reads in-place edits and rebinds replaced operands.
    """

    @lru_cache(maxsize=1)
    def bind(data: Data) -> wp.array:
        """Upload array descriptors and retain the owner through the cache.

        Args:
            data: Physical fields or commands.

        Returns:
            Device array of contiguous field views.
        """
        return describe_fields(runtime, tuple(data._leaves[key] for key in keys))

    return bind


def describe_fields(runtime: ModelRuntime, arrays: tuple[wp.array, ...]) -> wp.array:
    """Describe the scalar columns of a sequence of native arrays.

    Args:
        runtime: Device and precision.
        arrays: Contiguous inputs in packed order, owned by the caller.

    Returns:
        A device table of offsets, widths and flattened views. Each array
        contributes one shared row or one row per world. Keep the source
        arrays alive until the last kernel reading the views finishes.
    """
    field_type = _Field64 if runtime.dtype == "float64" else _Field32
    dtype = getattr(wp, runtime.dtype)
    if any(
        x.dtype != dtype or x.device != runtime.device or not x.is_contiguous
        for x in arrays
    ):
        raise ValueError(
            "Expected contiguous fields of the runtime precision and device"
        )
    # Use Warp's own structured dtype. Construct the contiguous 1D views in
    # bulk to avoid allocating a Python struct and a flattened array per field.
    fields = np.zeros(len(arrays), dtype=field_type.numpy_dtype())
    widths = fields["width"]
    widths[:] = [prod(x.shape[1:]) for x in arrays]
    fields["start"][1:] = np.cumsum(widths[:-1])
    views = fields["values"]
    views["data"] = [x.ptr or 0 for x in arrays]
    views["grad"] = [
        x.grad.ptr if x.grad is not None and x.grad.ptr else 0 for x in arrays
    ]
    views["ndim"] = 1
    views["shape"][:, 0] = [x.size for x in arrays]
    views["strides"][:, 0] = np.dtype(runtime.dtype).itemsize
    return wp.array(fields, dtype=field_type, device=runtime.device)
