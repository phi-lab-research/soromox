"""Coordinate-rate maps and their analytical derivatives across system families."""

import jax.numpy as jnp
from jax import Array

from soromox.utils.geometry.rotations import quaternion_multiply


def quaternion_rate(quaternion: Array, omega: Array) -> Array:
    """Map world angular velocity to a scalar-last quaternion rate.

    Args:
        quaternion: Stored quaternion, trailing shape ``(4,)``; not normalized.
        omega: World angular velocity, trailing shape ``(3,)``.

    Returns:
        Quaternion rate with broadcast leading axes and trailing shape ``(4,)``.
    """
    pure_omega = jnp.concatenate((omega, jnp.zeros_like(omega[..., :1])), axis=-1)
    return 0.5 * quaternion_multiply(pure_omega, quaternion)


def rate(q: Array, qd: Array, spatial_floating: bool) -> Array:
    """Evaluate the standard coordinate-rate map.

    Args:
        q: Configuration, trailing shape ``(nq,)``.
        qd: Generalized velocity, trailing shape ``(nv,)``, broadcast with ``q``.
        spatial_floating: Whether the first coordinates are a spatial base
            quaternion and position, with world angular and linear velocities.

    Returns:
        Coordinate rate, trailing shape ``(nq,)``. Fixed and planar bases use
        ``qd`` directly; spatial bases prepend the quaternion rate to ``qd[3:]``.
    """
    if not spatial_floating:
        return qd
    return jnp.concatenate(
        (quaternion_rate(q[..., :4], qd[..., :3]), qd[..., 3:]), axis=-1
    )


def direction(
    q: Array,
    qd: Array,
    dq: Array | None,
    dqd: Array | None,
    spatial_floating: bool,
) -> Array:
    """Apply the coordinate-rate derivative without forming Jacobian matrices.

    Args:
        q: Configuration, trailing shape ``(nq,)``.
        qd: Velocity, trailing shape ``(nv,)``, broadcast with ``q``.
        dq: Configuration direction with the shape of ``q``, or ``None``.
        dqd: Velocity direction with the shape of ``qd``, or ``None``.
        spatial_floating: Whether the map includes a spatial base quaternion.

    Returns:
        Rate direction, trailing shape ``(nq,)``. Quaternion derivatives use
        the bilinear product rule, including radial (non-unit) directions.
    """
    result = rate(q, jnp.zeros_like(qd) if dqd is None else dqd, spatial_floating)
    if spatial_floating and dq is not None:
        result = result.at[..., :4].add(quaternion_rate(dq[..., :4], qd[..., :3]))
    return result


def jacobians(q: Array, qd: Array, spatial_floating: bool) -> tuple[Array, Array]:
    """Assemble coordinate-rate Jacobians from the same bilinear map.

    Args:
        q: Unbatched configuration, shape ``(nq,)``.
        qd: Unbatched velocity, shape ``(nv,)``.
        spatial_floating: Whether the map includes a spatial base quaternion.

    Returns:
        Configuration and velocity Jacobians, shapes ``(nq, nq)`` and
        ``(nq, nv)``. Quaternion blocks evaluate the linear factors on basis
        vectors; translation and internal coordinate rates have identity blocks.
    """
    dtype = jnp.result_type(q, qd)
    kq = jnp.zeros((q.size, q.size), dtype=dtype)
    if not spatial_floating:
        return kq, jnp.eye(q.size, qd.size, dtype=dtype)
    kq = kq.at[:4, :4].set(quaternion_rate(jnp.eye(4, dtype=dtype), qd[:3]).T)
    kqd = jnp.zeros((q.size, qd.size), dtype=dtype)
    kqd = kqd.at[:4, :3].set(quaternion_rate(q[:4], jnp.eye(3, dtype=dtype)).T)
    kqd = kqd.at[4:, 3:].set(jnp.eye(qd.size - 3, dtype=dtype))
    return kq, kqd
