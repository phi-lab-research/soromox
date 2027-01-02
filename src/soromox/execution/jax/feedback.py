"""JAX operations for feedback and allocation."""

import jax
import jax.numpy as jnp

from ..runtime import ModelRuntime
from ..status import OPERATION_IDS, Status, StatusCode
from .status import make_status

zeros = jnp.zeros_like


def add(a: jax.Array, b: jax.Array, scale: float = 1.0) -> jax.Array:
    """Combine two force or error vectors.

    Args:
        a: First vector.
        b: Second vector.
        scale: Multiplier for the second vector.

    Returns:
        A vector per world.
    """
    return a + scale * b


def pd(
    kp: jax.Array,
    kd: jax.Array,
    error: jax.Array,
    desired: jax.Array,
    measured: jax.Array,
) -> jax.Array:
    """Apply a diagonal feedback law.

    Args:
        kp: Proportional gains.
        kd: Derivative gains.
        error: Position error.
        desired: Reference rate.
        measured: Observed rate.

    Returns:
        Feedback in the selected coordinates.
    """
    return kp * error + kd * (desired - measured)


def translation(pose: jax.Array) -> jax.Array:
    """Read a frame origin.

    Args:
        pose: World transforms.

    Returns:
        Cartesian positions in meters.
    """
    return pose[:, :3, 3]


def product(
    matrix: jax.Array,
    vector: jax.Array,
    *,
    linear: bool = False,
    transpose: bool = False,
) -> jax.Array:
    """Apply a mechanical matrix.

    Args:
        matrix: Matrix in each world.
        vector: Input direction.
        linear: Select translation rows of a Jacobian.
        transpose: Apply the transpose.

    Returns:
        Batched products.
    """
    if linear:
        matrix = matrix[:, 3:, :]
    if transpose:
        matrix = matrix.swapaxes(-1, -2)
    return jnp.einsum("wij,wj->wi", matrix, vector)


def solve(
    runtime: ModelRuntime, matrix: jax.Array, force: jax.Array
) -> tuple[jax.Array, Status]:
    """Allocate generalized force in effort order.

    Args:
        runtime: Bound nominal runtime.
        matrix: Square actuation map.
        force: Requested generalized force.

    Returns:
        Efforts and status, with zero output for singular rows.
    """
    efforts = jnp.linalg.solve(matrix, force[..., None])[..., 0]
    valid = jnp.all(jnp.isfinite(efforts), axis=1)
    codes = jnp.where(valid, 0, int(StatusCode.SINGULAR))
    codes = jnp.where(
        jnp.isfinite(force).all(axis=1), codes, int(StatusCode.INVALID_INPUT)
    )
    return jnp.where(valid[:, None], efforts, 0), make_status(
        codes, OPERATION_IDS["allocation"]
    )


def valid(status: Status) -> jax.Array:
    """Identify successful worlds.

    Args:
        status: Earlier diagnostics.

    Returns:
        Device validity mask.
    """
    return status.code == 0
