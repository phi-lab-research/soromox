"""Hamilton quaternions with spatial angular velocities."""

import jax
import jax.numpy as jnp
from jax import Array

from .lie_algebra.so3 import skew


def tracing(x: Array) -> bool:
    """Check JAX tracing.

    Args:
        x: Native array.

    Returns:
        Whether host validation must be deferred.
    """
    return isinstance(x, jax.core.Tracer)


def quaternion_matrix(quaternion: Array) -> Array:
    """Convert xyzw orientation into an orthogonal matrix.

    Args:
        quaternion: One nonzero quaternion.

    Returns:
        Rotation from local to world axes.
    """
    unit = quaternion / jnp.linalg.norm(quaternion)
    cross = skew(unit[:3])
    return jnp.eye(3, dtype=unit.dtype) + 2 * (unit[3] * cross + cross @ cross)


def velocity_map(q: Array) -> Array:
    """Assemble the free base coordinate rate map.

    Args:
        q: Stored configuration in one world.

    Returns:
        Matrix N mapping velocity to configuration rate.
    """
    rotation = 0.5 * jnp.vstack(
        (q[3] * jnp.eye(3, dtype=q.dtype) - skew(q[:3]), -q[:3])
    )
    return jnp.eye(q.size, q.size - 1, k=-1, dtype=q.dtype).at[:4, :3].set(rotation)


def transform(
    q: Array, operand: Array, mode: str, free: bool, scale: float = 1.0
) -> Array:
    """Compute rates, left retraction, normalization or inverse displacement.

    Args:
        q: Configuration rows.
        operand: Velocity, displacement or endpoint rows.
        mode: Requested operation.
        free: Whether the root stores a quaternion.
        scale: Multiplier for retraction increments.

    Returns:
        Native world rows with the requested coordinate width.
    """
    if not free:
        if mode == "rate":
            return operand
        return operand - q if mode == "difference" else q + scale * operand
    if mode == "rate":
        return jax.vmap(lambda x, v: velocity_map(x) @ v)(q, operand)
    if mode in ("lift", "project", "lift_transpose", "project_transpose"):
        matrix = jax.vmap(velocity_map)(q)
        if mode.startswith("project"):
            matrix = matrix.at[:, :4].multiply(
                (4 / jnp.sum(q[:, :4] ** 2, axis=1))[:, None, None]
            )
        if mode in ("project", "lift_transpose"):
            matrix = jnp.swapaxes(matrix, -2, -1)
        return jnp.einsum("wij,wj->wi", matrix, operand)

    def unit(x: Array) -> Array:
        """Normalize orientations.

        Args:
            x: Stored xyzw components.

        Returns:
            Unit quaternion rows.
        """
        return x / jnp.linalg.norm(x, axis=1, keepdims=True)

    def product(a: Array, b: Array) -> Array:
        """Compute the Hamilton product.

        Args:
            a: Left factors.
            b: Right factors.

        Returns:
            Product rows.
        """
        u, v = a[:, :3], b[:, :3]
        return jnp.concatenate(
            (
                a[:, 3:] * v + b[:, 3:] * u + jnp.cross(u, v),
                a[:, 3:] * b[:, 3:] - jnp.sum(u * v, axis=1, keepdims=True),
            ),
            axis=1,
        )

    base = unit(q[:, :4])
    if mode == "normalize":
        return q.at[:, :4].set(base)
    if mode == "difference":
        delta = product(unit(operand[:, :4]), base.at[:, :3].multiply(-1))
        delta = jnp.where(delta[:, 3:] < 0, -delta, delta)
        vec = delta[:, :3]
        norm2 = jnp.sum(vec * vec, axis=1, keepdims=True)
        norm = jnp.sqrt(jnp.where(norm2 > 1e-14, norm2, 1.0))
        factor = jnp.where(
            norm2 > 1e-14, 2 * jnp.arctan2(norm, delta[:, 3:]) / norm, 2.0 + norm2 / 3
        )
        factor = jnp.where(delta[:, 3:] <= 1.0e-7, jnp.nan, factor)
        return jnp.concatenate((vec * factor, operand[:, 4:] - q[:, 4:]), axis=1)
    vec = 0.5 * scale * operand[:, :3]
    norm2 = jnp.sum(vec * vec, axis=1, keepdims=True)
    norm = jnp.sqrt(jnp.where(norm2 > 1e-14, norm2, 1.0))
    factor = jnp.where(norm2 > 1e-14, jnp.sinc(norm / jnp.pi), 1.0 - norm2 / 6)
    real = jnp.where(norm2 > 1e-14, jnp.cos(norm), 1.0 - norm2 / 2)
    rotation = product(jnp.concatenate((vec * factor, real), axis=1), base)
    return jnp.concatenate((unit(rotation), q[:, 4:] + scale * operand[:, 3:]), axis=1)


def rates(state: object) -> Array:
    """Read stored configuration rates.

    Args:
        state: Free base runtime state.

    Returns:
        Configuration derivative.
    """
    return transform(state.q, state.v, "rate", True)


def local(poses: Array, columns: Array) -> Array:
    """Rotate both blocks of point velocity into local axes.

    Args:
        poses: Frame transforms.
        columns: World Jacobians.

    Returns:
        Local Jacobians.
    """
    rotate = jnp.swapaxes(poses[..., :3, :3], -1, -2)
    return jnp.concatenate(
        (rotate @ columns[..., :3, :], rotate @ columns[..., 3:, :]), axis=-2
    )
