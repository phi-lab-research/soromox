"""JAX diagnostics carried as auxiliary arrays through transformations."""

import jax
import jax.numpy as jnp

from ..status import Status

jax.tree_util.register_dataclass(Status)


def make_status(code: jax.Array, operation: int = 0, field: int = -1) -> Status:
    """Pack per-world numerical failures into a pytree.

    Args:
        code: One integer per world.
        operation: Numeric query identifier.
        field: Input field ID when known.

    Returns:
        Device status in global world order.
    """
    code = jax.lax.stop_gradient(jnp.asarray(code, dtype=jnp.int32))
    return Status(
        jnp.arange(code.size, dtype=jnp.int32),
        code,
        jnp.full_like(code, operation),
        jnp.full_like(code, field),
        jnp.full_like(code, -1),
        jnp.full(code.shape, jnp.nan),
    )


def merge_status(first: Status, second: Status) -> Status:
    """Keep the earliest failure in each world.

    Args:
        first: Earlier diagnostics.
        second: Later diagnostics.

    Returns:
        Selected diagnostic rows.
    """
    return jax.tree.map(lambda a, b: jnp.where(first.code != 0, a, b), first, second)
