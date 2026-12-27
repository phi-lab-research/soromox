"""Native descriptors for heterogeneous fields of a single model group."""

from collections.abc import Callable
from functools import lru_cache
from math import prod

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
    fields = []
    start = 0
    for source in arrays:
        field = field_type()
        field.start = start
        field.width = prod(source.shape[1:])
        start += field.width
        field.values = source.flatten()
        fields.append(field)
    return wp.array(fields, dtype=field_type, device=runtime.device)
