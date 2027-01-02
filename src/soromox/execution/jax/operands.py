"""JAX device and operand bindings."""

from typing import Any, TypeVar

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec

from ..arrays import Control, Parameters, State
from ..runtime import ModelRuntime
from .devices import primary_device
from .status import make_status

_Fields = TypeVar("_Fields")


def _register(cls: type) -> None:
    """Keep runtime and handle identity static across traces."""
    jax.tree_util.register_pytree_node(
        cls,
        lambda data: (
            tuple(data._leaves.values()),
            (data.runtime, tuple(data._leaves)),
        ),
        lambda meta, values: cls(meta[0], dict(zip(meta[1], values, strict=True))),
    )


for _container in (Parameters, Control, State):
    _register(_container)


def array(runtime: ModelRuntime, value: Any) -> jax.Array:
    """Place authoring defaults on the selected device.

    Args:
        runtime: Receiving runtime.
        value: Host values.

    Returns:
        A native array.
    """
    return jnp.asarray(value, dtype=runtime.dtype, device=runtime.device)


def is_tracer(value: object) -> bool:
    """Identify an abstract JAX operand during a transformation.

    Args:
        value: Operand supplied to a backend operation.

    Returns:
        True for JAX tracers, including values traced by jit, vmap and grad.
    """
    return isinstance(value, jax.core.Tracer)


def can_read_on_host(value: jax.Array) -> bool:
    """Check whether a numerical result can be inspected by Python.

    Args:
        value: JAX result of a backend operation.

    Returns:
        True when the result is a concrete array.
    """
    return not is_tracer(value)


def validate(runtime: ModelRuntime, value: Any, name: str) -> None:
    """Check type, precision and placement without reading device values.

    Args:
        runtime: Selected runtime.
        value: Native leaf or tracer.
        name: Field for diagnostics.
    """
    if not (
        isinstance(value, jax.Array) or is_tracer(value)
    ) or value.dtype != np.dtype(runtime.dtype):
        raise TypeError(f"{name}: expected JAX {runtime.dtype}")
    devices = (
        runtime.device.device_set
        if isinstance(runtime.device, jax.sharding.NamedSharding)
        else {runtime.device}
    )
    if can_read_on_host(value) and value.devices() != devices:
        raise ValueError(f"{name}: expected {runtime.device}")


def import_array(runtime: ModelRuntime, value: Any, copy: bool) -> jax.Array:
    """Receive native or DLPack inputs at a host boundary.

    Args:
        runtime: Receiving runtime.
        value: Numeric producer.
        copy: Require a fresh buffer or an exact alias.

    Returns:
        The validated JAX array.
    """
    if is_tracer(value):
        raise ValueError("Import arrays outside tracing")
    if not isinstance(value, jax.Array):
        if not hasattr(value, "__dlpack__"):
            raise TypeError("Expected an array with DLPack support")
        value = jax.dlpack.from_dlpack(
            value, device=primary_device(runtime.device), copy=copy
        )
        if copy and isinstance(runtime.device, jax.sharding.NamedSharding):
            value = jax.device_put(value, runtime.device)
    elif copy:
        value = jax.device_put(value, runtime.device).copy()
    validate(runtime, value, "import")
    return value


def broadcast(value: jax.Array, num_worlds: int) -> jax.Array:
    """Expand only the world axis.

    Args:
        value: Array with one or num_worlds rows.
        num_worlds: Destination world count.

    Returns:
        World-major array.
    """
    return jnp.broadcast_to(value, (num_worlds, *value.shape[1:]))


def combine(values: list, mode: str) -> jax.Array:
    """Gather compatible parameter or command leaves.

    Args:
        values: Requested leaves in handle order.
        mode: Stack entities or concatenate channels.

    Returns:
        Array with the largest required row count.
    """
    num_worlds = max(x.shape[0] for x in values)
    join = jnp.stack if mode == "stack" else jnp.concatenate
    return join([broadcast(x, num_worlds) for x in values], axis=1)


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
    num_rows = value.shape[0]
    return value.reshape(num_rows, -1)[:, start : start + int(np.prod(shape))].reshape(
        num_rows, *shape
    )


def update(
    source: jax.Array,
    value: jax.Array,
    num_worlds: int,
    rows: tuple | None,
    cols: tuple | None,
    is_mutable: bool,
    is_state: bool,
) -> jax.Array:
    """Scatter selected values while preserving shared gradients.

    Args:
        source: Input leaf.
        value: Replacement values.
        num_worlds: Number of instances.
        rows: Local rows or all.
        cols: Vector columns or all.
        is_mutable: Always false for JAX.
        is_state: Require independent state rows.

    Returns:
        Updated immutable leaf.
    """
    if rows is None and cols is None:
        return broadcast(value, num_worlds) if is_state else value
    source = broadcast(source, num_worlds)
    r = jnp.arange(num_worlds) if rows is None else jnp.array(rows)
    if cols is None:
        return source.at[r].set(value)
    return source.at[r[:, None], jnp.array(cols, dtype=int)].set(value)


def status(runtime: ModelRuntime) -> Any:
    """Allocate success codes.

    Args:
        runtime: Bound world layout.

    Returns:
        Device status.
    """
    return make_status(
        jnp.zeros(runtime.num_worlds, dtype=jnp.int32, device=runtime.device)
    )


def partition_worlds(device: NamedSharding, fields: _Fields) -> _Fields:
    """Distribute independent rows inside a compiled query or rollout.

    Args:
        device: Replicated placement on the user supplied world mesh.
        fields: Array tree with a leading world axis on each leaf.

    Returns:
        Globally shaped fields with shared rows replicated. XLA handles
        uneven partitions inside the compiled operation.
    """
    rows = NamedSharding(device.mesh, PartitionSpec("world"))

    def partition(value: jax.Array) -> jax.Array:
        """Place one numeric field on the mesh.

        Args:
            value: A singleton or one row per world.

        Returns:
            The same global field with its partitioning specified.
        """
        if not is_tracer(value):
            return value
        return jax.lax.with_sharding_constraint(
            value, rows if value.shape[0] > 1 else device
        )

    return jax.tree.map(partition, fields)


def map_worlds(function: Any, num_worlds: int, *values: jax.Array) -> Any:
    """Vectorize a single-world operation with unmapped shared inputs.

    Args:
        function: Pure operation on one world.
        num_worlds: World count even when every source is shared.
        *values: Leaves with a leading singleton or world dimension.

    Returns:
        Batched results in world order.
    """
    axes = tuple(None if x.shape[0] == 1 else 0 for x in values)
    return jax.vmap(function, in_axes=axes, axis_size=num_worlds)(
        *(x[0] if axis is None else x for x, axis in zip(values, axes, strict=True))
    )
