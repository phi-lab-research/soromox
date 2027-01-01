"""JAX rotation vectors and SO(3) exponential and logarithm maps."""

import jax.numpy as jnp
from jax import Array

from .jacobian_coefficients import (
    angle_minus_sine_over_angle_cubed,
    one_minus_cosine_over_angle_squared,
    sine_over_angle,
    translation_coefficients,
)


def rotation_angle(omega: Array, eps: float | Array = 1e-10) -> Array:
    """Return the rotation angle with a finite derivative at zero.

    The function returns ``norm(omega)`` outside the ``eps`` ball and exact zero
    inside it. This avoids evaluating ``sqrt(dot(omega, omega))`` at the origin
    in branches that are meant to use small-angle series expansions.

    Args:
        omega: Rotation vector with shape ``(3,)`` or ``(3, 1)``.
        eps: Nonnegative threshold in radians.

    Returns:
        Regularized rotation angle in radians.
    """
    omega = jnp.asarray(omega).reshape(-1)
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


def left_jacobian(omega: Array) -> Array:
    """Map rotation vector rates into angular velocity in parent axes.

    Args:
        omega: Three exponential rotation coordinates in radians.

    Returns:
        Three by three left Jacobian, including its small angle limit.
    """
    angle = rotation_angle(omega)
    cosine = one_minus_cosine_over_angle_squared(angle)
    sine = angle_minus_sine_over_angle_cubed(angle)
    return (
        (1 - sine * (omega @ omega)) * jnp.eye(3, dtype=omega.dtype)
        + cosine * skew(omega)
        + sine * jnp.outer(omega, omega)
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
        eps: Nonnegative threshold in radians. If ``norm(omega) <= eps``,
            the small-angle series branch is used.

    Returns:
        Rotation matrix with shape ``(3, 3)``.
    """
    omega = jnp.asarray(omega).reshape(-1)
    theta = rotation_angle(omega, eps)
    sinc = sine_over_angle(theta, eps)
    cosc = one_minus_cosine_over_angle_squared(theta, eps)
    # Use the actual squared norm even inside the regularization interval.
    identity = jnp.eye(3, dtype=omega.dtype)
    return (
        (1 - cosc * jnp.sum(omega * omega)) * identity
        + sinc * skew(omega)
        + cosc * jnp.outer(omega, omega)
    )


def log(rotation: Array) -> Array:
    """Compute the principal rotation vector, flagging the cut at pi.

    Args:
        rotation: Rotation matrix with shape ``(3, 3)``.

    Returns:
        Principal rotation vector in radians. The sign of the axis is ambiguous at a
        half turn, where the function returns NaNs.
    """
    vector = vee(rotation)
    squared = vector @ vector
    cosine = (jnp.trace(rotation) - 1) / 2
    sine = jnp.sqrt(jnp.where(squared > 1e-12, squared, 1.0))
    factor = jnp.where(
        squared > 1e-12, jnp.arctan2(sine, cosine) / sine, 1 + squared / 6
    )
    return vector * jnp.where((cosine < 0) & (squared <= 1e-12), jnp.nan, factor)


def from_planar_rotation(rotation: Array) -> Array:
    """Embed an xy rotation about the spatial z axis.

    Args:
        rotation: 2 by 2 planar rotation.

    Returns:
        3 by 3 rotation that preserves the z axis.
    """
    return jnp.eye(3, dtype=rotation.dtype).at[:2, :2].set(rotation)


def rotation_vector_jacobian_and_bias(
    rotation_vector: Array,
    angular_jacobian: Array,
    generalized_velocity: Array,
    angular_bias_acceleration: Array,
) -> tuple[Array, Array]:
    """Map relative angular motion to derivatives of the principal rotation vector.

    Args:
        rotation_vector: Principal rotation vector.
        angular_jacobian: Angular velocity columns in the first frame.
        generalized_velocity: Generalized velocity.
        angular_bias_acceleration: Relative angular acceleration in the rotating first frame.

    Returns:
        Logarithm Jacobian and its convective acceleration.
    """
    squared = rotation_vector @ rotation_vector
    small = squared < 0.01
    half = jnp.sqrt(jnp.where(small, 1, squared)) / 2
    coefficient = jnp.where(
        small,
        1 / 12
        + squared
        * (
            1 / 720
            + squared * (1 / 30240 + squared * (1 / 1209600 + squared / 47900160))
        ),
        (1 - half / jnp.tan(half)) / (4 * half**2),
    )
    spin = skew(rotation_vector)
    inverse = (
        jnp.eye(3, dtype=rotation_vector.dtype)
        - 0.5 * spin
        + coefficient * (spin @ spin)
    )
    columns = inverse @ angular_jacobian
    rate = columns @ generalized_velocity
    _, c, db, dc, _, _ = translation_coefficients(squared)
    first = spin @ rate
    # Differentiate omega = J(rotation_vector) rate and solve for the acceleration.
    change = 2 * (rotation_vector @ rate) * (
        db * first + dc * (spin @ first)
    ) + c * jnp.cross(rate, first)
    return columns, inverse @ (angular_bias_acceleration - change)
