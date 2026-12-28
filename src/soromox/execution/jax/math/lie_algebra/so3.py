"""JAX rotation vectors and SO(3) exponential maps."""

import jax.numpy as jnp
from jax import Array

from .jacobian_coefficients import (
    one_minus_cosine_over_angle_squared,
    sine_over_angle,
)


def _rotation_magnitude(omega: Array, eps: float | Array) -> Array:
    """Return a differentiability-aware norm of a rotation vector.

    The helper returns ``norm(omega)`` outside the ``eps`` ball and exact zero
    inside it. This avoids evaluating ``sqrt(dot(omega, omega))`` at the origin
    in branches that are meant to use small-angle series expansions.

    Args:
        omega: Rotation vector with shape ``(3,)``.
        eps: Small nonnegative scalar threshold.

    Returns:
        Scalar array containing the regularized rotation angle.
    """
    theta_sq = jnp.dot(omega, omega)
    eps_arr = jnp.asarray(eps, dtype=omega.dtype)
    small = theta_sq <= eps_arr**2
    theta_sq_safe = jnp.where(small, jnp.ones_like(theta_sq), theta_sq)
    theta_regular = jnp.sqrt(theta_sq_safe)
    return jnp.where(small, jnp.zeros_like(theta_sq), theta_regular)


def vee(matrix: Array) -> Array:
    """Extract the vector coordinate of the skew part of a matrix.

    This is the inverse of :func:`skew` for matrices in ``so(3)``. For a
    general matrix, it first projects onto ``so(3)`` using
    ``0.5 * (matrix - matrix.T)``. In particular,
    ``vee(skew(omega)) == omega``.

    Args:
        matrix: Matrix with shape ``(3, 3)``.

    Returns:
        Vector with shape ``(3,)`` in ``[x, y, z]`` order.
    """
    matrix = jnp.asarray(matrix)
    return 0.5 * jnp.array(
        [
            matrix[2, 1] - matrix[1, 2],
            matrix[0, 2] - matrix[2, 0],
            matrix[1, 0] - matrix[0, 1],
        ],
        dtype=matrix.dtype,
    )


def skew(vector: Array) -> Array:
    """Return the ``so(3)`` skew-symmetric cross-product matrix.

    For a vector ``a = [x, y, z]``, the returned matrix ``a_hat`` satisfies
    ``a_hat @ b == cross(a, b)`` for any Cartesian 3-vector ``b``. This is the
    matrix representation used by ``SO(3)`` and the rotational blocks of
    spatial ``SE(3)`` operators.

    Args:
        vector: Vector with shape ``(3,)`` or ``(3, 1)`` in Cartesian
            ``[x, y, z]`` order.

    Returns:
        Array with shape ``(3, 3)`` containing the skew-symmetric
        cross-product matrix.
    """
    vector = jnp.asarray(vector).reshape(-1)
    x, y, z = vector
    return jnp.array(
        [[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]],
        dtype=vector.dtype,
    )


def exp(omega: Array, eps: float | Array = 1e-10) -> Array:
    """Compute the Lie-group exponential from ``so(3)`` to ``SO(3)``.

    The input is an axis-angle rotation vector. The function evaluates
    Rodrigues' formula and switches to a Taylor series near zero rotation to
    avoid singular divisions.

    Args:
        omega: Rotation vector with shape ``(3,)`` or ``(3, 1)``. Its direction
            is the rotation axis and its Euclidean norm is the angle in
            radians.
        eps: Small nonnegative scalar threshold. If ``norm(omega) <= eps``,
            the small-angle series branch is used.

    Returns:
        Rotation matrix with shape ``(3, 3)``.
    """
    omega = jnp.asarray(omega).reshape(-1)
    theta = _rotation_magnitude(omega, eps)
    return _rodrigues(omega, theta, eps)


def _rodrigues(omega: Array, theta: Array, eps: float | Array) -> Array:
    """Evaluate Rodrigues' formula without a batched matrix multiplication.

    Args:
        omega: Rotation vector.
        theta: Regularized rotation angle.
        eps: Minimum threshold for the series expansion.

    Returns:
        Rotation matrix with shape ``(3, 3)``.
    """
    sinc = sine_over_angle(theta, eps)
    cosc = one_minus_cosine_over_angle_squared(theta, eps)
    # Use the actual squared norm even inside the regularization interval.
    identity = jnp.eye(3, dtype=omega.dtype)
    return (
        (1 - cosc * jnp.sum(omega * omega)) * identity
        + sinc * skew(omega)
        + cosc * jnp.outer(omega, omega)
    )
