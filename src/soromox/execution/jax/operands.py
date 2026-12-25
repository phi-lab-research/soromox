"""JAX device and operand bindings."""

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from ..arrays import Control, Parameters, State
from ..runtime import ModelRuntime
from .status import make_status

for cls in (Parameters, Control, State):
    jax.tree_util.register_pytree_node(
        cls,
        lambda data: (
            tuple(data._leaves.values()),
            (data.runtime, tuple(data._leaves)),
        ),
        lambda meta, values, cls=cls: cls(
            meta[0], dict(zip(meta[1], values, strict=True))
        ),
    )


def select_device(device: str | None, dtype: str) -> jax.Device:
    """Select one addressable device without changing global JAX settings.

    Args:
        device: Platform and optional local index.
        dtype: Required floating point precision.

    Returns:
        The selected device.
    """
    if dtype == "float64" and not jax.config.x64_enabled:
        raise ValueError("Enable jax_enable_x64 before preparing float64")
    if device is None:
        return jax.local_devices()[0]
    platform, _, index = device.partition(":")
    devices = jax.local_devices(backend="gpu" if platform == "cuda" else platform)
    if index and (not index.isdigit() or int(index) >= len(devices)):
        raise ValueError(f"Unknown JAX device {device}")
    return devices[int(index or 0)]


def unsupported(model: object, name: str) -> str:
    """Report operations awaiting a backend implementation.

    Args:
        model: Built mechanism.
        name: Requested operation.

    Returns:
        Reason the operation cannot be bound.
    """
    return "operation unavailable"


def array(run: ModelRuntime, value: Any) -> jax.Array:
    """Place authoring defaults on the selected device.

    Args:
        run: Receiving runtime.
        value: Host values.

    Returns:
        A native array.
    """
    return jnp.asarray(value, dtype=run.dtype, device=run.device)


def validate(run: ModelRuntime, value: Any, name: str) -> None:
    """Check type, precision and placement without reading device values.

    Args:
        run: Selected runtime.
        value: Native leaf or tracer.
        name: Field for diagnostics.
    """
    if not isinstance(value, (jax.Array, jax.core.Tracer)) or value.dtype != np.dtype(
        run.dtype
    ):
        raise TypeError(f"{name}: expected JAX {run.dtype}")
    if not isinstance(value, jax.core.Tracer) and value.devices() != {run.device}:
        raise ValueError(f"{name}: expected {run.device}")


def import_array(run: ModelRuntime, value: Any, copy: bool) -> jax.Array:
    """Receive native or DLPack inputs at a host boundary.

    Args:
        run: Receiving runtime.
        value: Numeric producer.
        copy: Require a fresh buffer or an exact alias.

    Returns:
        The validated JAX array.
    """
    if isinstance(value, jax.core.Tracer):
        raise ValueError("Import arrays outside tracing")
    if not isinstance(value, jax.Array):
        if not hasattr(value, "__dlpack__"):
            raise TypeError("Expected an array with DLPack support")
        value = jax.dlpack.from_dlpack(value, device=run.device, copy=copy)
    elif copy:
        value = jax.device_put(value, run.device).copy()
    validate(run, value, "import")
    return value


def broadcast(value: jax.Array, count: int) -> jax.Array:
    """Expand only the world axis.

    Args:
        value: Array with one or count rows.
        count: Destination world count.

    Returns:
        World-major array.
    """
    return jnp.broadcast_to(value, (count, *value.shape[1:]))


def combine(values: list, mode: str) -> jax.Array:
    """Gather compatible parameter or command leaves.

    Args:
        values: Requested leaves in handle order.
        mode: Stack entities or concatenate channels.

    Returns:
        Array with the largest required row count.
    """
    count = max(x.shape[0] for x in values)
    join = jnp.stack if mode == "stack" else jnp.concatenate
    return join([broadcast(x, count) for x in values], axis=1)


def gather(source: jax.Array, rows: tuple | None, cols: tuple | None) -> jax.Array:
    """Read explicit row and column indices.

    Args:
        source: Native source array.
        rows: Local world indices.
        cols: Mechanical column order.

    Returns:
        Selected values retaining the world dimension.
    """
    if rows is not None:
        source = (
            broadcast(source, len(rows))
            if source.shape[0] == 1
            else source[jnp.array(rows)]
        )
    return source if cols is None else source[:, jnp.array(cols, dtype=int)]


def extract(value: jax.Array, start: int, shape: tuple) -> jax.Array:
    """Split a packed field into independent leaves.

    Args:
        value: Batched packed input.
        start: Flat offset within each row.
        shape: Leaf dimensions.

    Returns:
        Batched leaf.
    """
    n = value.shape[0]
    return value.reshape(n, -1)[:, start : start + int(np.prod(shape))].reshape(
        n, *shape
    )


def update(
    source: jax.Array,
    value: jax.Array,
    count: int,
    rows: tuple | None,
    cols: tuple | None,
    mutable: bool,
    state: bool,
) -> jax.Array:
    """Scatter selected values while preserving shared gradients.

    Args:
        source: Input leaf.
        value: Replacement values.
        count: Number of instances.
        rows: Local rows or all.
        cols: Vector columns or all.
        mutable: Always false for JAX.
        state: Require independent state rows.

    Returns:
        Updated immutable leaf.
    """
    if rows is None and cols is None:
        return broadcast(value, count) if state else value
    source = broadcast(source, count)
    r = jnp.arange(count) if rows is None else jnp.array(rows)
    if cols is None:
        return source.at[r].set(value)
    return source.at[r[:, None], jnp.array(cols, dtype=int)].set(value)


def status(run: ModelRuntime) -> Any:
    """Allocate success codes.

    Args:
        run: Bound world layout.

    Returns:
        Device status.
    """
    return make_status(jnp.zeros(run.num_worlds, dtype=jnp.int32, device=run.device))


def map_worlds(function: Any, count: int, *values: jax.Array) -> Any:
    """Vectorize a single-world operation with unmapped shared inputs.

    Args:
        function: Pure operation on one world.
        count: World count even when every source is shared.
        *values: Leaves with a leading singleton or world dimension.

    Returns:
        Batched results in world order.
    """
    axes = tuple(None if x.shape[0] == 1 else 0 for x in values)
    return jax.vmap(function, in_axes=axes, axis_size=count)(
        *(x[0] if axis is None else x for x, axis in zip(values, axes, strict=True))
    )
