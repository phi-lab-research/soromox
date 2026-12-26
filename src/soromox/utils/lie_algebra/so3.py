"""Lie group and Lie algebra operators for spatial rotations.

This module contains pure ``SO(3)`` / ``so(3)`` operations. Rotation vectors
use axis-angle coordinates: the vector direction is the rotation axis and its
Euclidean norm is the rotation angle in radians.
"""

__all__ = ["skew", "vee", "exp", "log"]

import jax.numpy as jnp
from jax import Array, lax

from soromox.execution.jax.math.lie_algebra.so3 import exp, skew, vee
from soromox.utils.numerics import eps_for_dtype, safe_norm, safe_sqrt


def _normalize_vector(vec: Array, eps: float | Array) -> Array:
    """Normalize a vector while keeping zero vectors finite.

    Args:
        vec: Vector with shape ``(3,)``.
        eps: Small nonnegative scalar threshold. Vectors with norm less than or
            equal to ``eps`` are returned unchanged.

    Returns:
        Vector with shape ``(3,)``. Nonzero vectors are unit length; near-zero
        vectors remain finite.
    """
    norm = safe_norm(vec)
    denominator = jnp.where(norm > eps, norm, jnp.ones((), dtype=vec.dtype))
    return jnp.where(norm > eps, vec / denominator, vec)


def _axis_near_pi(R: Array, eps: float | Array) -> Array:
    """Extract a rotation axis from a matrix whose angle is close to ``pi``.

    The usual skew-part formula divides by ``sin(theta)`` and is singular at
    ``theta = pi``. This helper instead reconstructs the principal axis from
    the largest diagonal entry of the rotation matrix. The sign is determined
    by the corresponding symmetric off-diagonal entries, which is the standard
    near-180-degree branch for the ``SO(3)`` logarithm.

    Args:
        R: Rotation matrix with shape ``(3, 3)`` whose principal angle is close
            to ``pi``.
        eps: Small nonnegative scalar used to keep denominators finite.

    Returns:
        Unit rotation axis with shape ``(3,)``.
    """

    def _x_axis(_: None) -> Array:
        x = 0.5 * safe_sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        denom = jnp.maximum(4.0 * x, eps)
        return jnp.array(
            [x, (R[0, 1] + R[1, 0]) / denom, (R[0, 2] + R[2, 0]) / denom],
            dtype=R.dtype,
        )

    def _y_axis(_: None) -> Array:
        y = 0.5 * safe_sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        denom = jnp.maximum(4.0 * y, eps)
        return jnp.array(
            [(R[0, 1] + R[1, 0]) / denom, y, (R[1, 2] + R[2, 1]) / denom],
            dtype=R.dtype,
        )

    def _z_axis(_: None) -> Array:
        z = 0.5 * safe_sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        denom = jnp.maximum(4.0 * z, eps)
        return jnp.array(
            [(R[0, 2] + R[2, 0]) / denom, (R[1, 2] + R[2, 1]) / denom, z],
            dtype=R.dtype,
        )

    axis = lax.cond(
        (R[0, 0] >= R[1, 1]) & (R[0, 0] >= R[2, 2]),
        _x_axis,
        lambda _: lax.cond(R[1, 1] >= R[2, 2], _y_axis, _z_axis, operand=None),
        operand=None,
    )
    return _normalize_vector(axis, eps)


def log(R: Array, eps: float | Array = 1e-10) -> Array:
    """Compute the principal Lie-group logarithm from ``SO(3)`` to ``so(3)``.

    The returned vector is the principal axis-angle coordinate of ``R``. Its
    norm is in ``[0, pi]`` and its direction is the corresponding rotation
    axis. The implementation uses the skew part of ``R`` in the regular case,
    a first-order series near identity, and a diagonal-axis reconstruction near
    ``pi`` where the skew part becomes singular.

    Args:
        R: Rotation matrix with shape ``(3, 3)``.
        eps: Small nonnegative scalar threshold used for normalization and
            small-angle handling.

    Returns:
        Rotation vector with shape ``(3,)`` whose Euclidean norm is the
        principal rotation angle in radians.
    """
    R = jnp.asarray(R)
    trace_R = jnp.trace(R)
    skew_part = R - R.T
    skew_vec = vee(skew_part)
    eps_arr = eps_for_dtype(eps, R.dtype)

    cos_theta = jnp.clip((trace_R - 1.0) * 0.5, -1.0, 1.0)
    skew_norm_sq = jnp.dot(skew_vec, skew_vec)
    small_sine = skew_norm_sq <= eps_arr**2
    skew_norm_sq_safe = jnp.where(small_sine, jnp.ones_like(skew_norm_sq), skew_norm_sq)
    sin_theta = 0.5 * jnp.where(
        small_sine, jnp.zeros_like(skew_norm_sq), jnp.sqrt(skew_norm_sq_safe)
    )
    theta = jnp.arctan2(sin_theta, cos_theta)
    pi = jnp.asarray(jnp.pi, dtype=R.dtype)

    small_threshold = jnp.maximum(jnp.asarray(1e-8, dtype=R.dtype), eps_arr)
    near_pi_threshold = jnp.asarray(1e-6, dtype=R.dtype)

    def _small(_: None) -> Array:
        return 0.5 * skew_vec

    def _regular(_: None) -> Array:
        sine_safe = jnp.where(
            theta <= small_threshold, jnp.ones_like(theta), jnp.sin(theta)
        )
        scale = theta / (2.0 * sine_safe)
        return scale * skew_vec

    def _large(_: None) -> Array:
        axis = _axis_near_pi(R, eps_arr)
        return theta * axis

    return lax.cond(
        theta <= small_threshold,
        _small,
        lambda _: lax.cond(
            jnp.abs(pi - theta) <= near_pi_threshold,
            _large,
            _regular,
            operand=None,
        ),
        operand=None,
    )
