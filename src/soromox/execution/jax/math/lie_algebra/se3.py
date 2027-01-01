"""Rigid transformations from angular and linear exponential coordinates."""

import jax
import jax.numpy as jnp
from jax import Array

from ..linear_algebra import motion_matrix_product
from . import so2, so3
from .jacobian_coefficients import (
    angle_minus_sine_over_angle_cubed,
    one_minus_cosine_over_angle_squared,
    translation_coefficients,
)


def bracket(left: Array, right: Array) -> Array:
    """Evaluate the se(3) bracket over arbitrary trailing column axes.

    Args:
        left: Left angular and linear components on axis one.
        right: Right components, broadcastable against left.

    Returns:
        Angular and linear commutator components on axis one.
    """
    a, b = left[:, :3], right[:, :3]
    return jnp.concatenate(
        (
            jnp.cross(a, b, axis=1),
            jnp.cross(a, right[:, 3:], axis=1) + jnp.cross(left[:, 3:], b, axis=1),
        ),
        axis=1,
    )


def exp(xi: Array, eps: float | Array = 1e-10) -> Array:
    """Compute the Lie-group exponential from ``se(3)`` to ``SE(3)``.

    The SO(3) left Jacobian maps the linear coordinates to translation.

    Args:
        xi: Spatial twist with shape ``(6,)`` or ``(6, 1)`` in
            ``[omega_x, omega_y, omega_z, v_x, v_y, v_z]`` order.
        eps: Minimum small-angle series threshold. A dtype-aware threshold may
            select the series over a larger interval to preserve Hessian
            accuracy near zero rotation.

    Returns:
        Homogeneous ``SE(3)`` transform with shape ``(4, 4)``.
    """
    xi = jnp.asarray(xi).reshape(-1)
    omega, linear = xi[:3], xi[3:]
    theta = so3.rotation_angle(omega, eps)
    cosc = one_minus_cosine_over_angle_squared(theta, eps)
    tanc = angle_minus_sine_over_angle_cubed(theta, eps)
    # Apply the left Jacobian directly via the vector triple product.
    translation = (
        (1 - tanc * jnp.sum(omega * omega)) * linear
        + cosc * jnp.cross(omega, linear)
        + tanc * jnp.sum(omega * linear) * omega
    )
    return jnp.block(
        [
            [so3.exp(omega, eps), translation[:, None]],
            [jnp.zeros((1, 3), dtype=xi.dtype), jnp.ones((1, 1), dtype=xi.dtype)],
        ]
    )


def from_planar_pose(pose: Array) -> Array:
    """Embed a planar pose in the spatial xy plane.

    Args:
        pose: Heading in radians and Cartesian x and y displacement in meters.

    Returns:
        4 by 4 homogeneous transform that preserves the z coordinate.
    """
    rotation = so3.from_planar_rotation(so2.exp(pose[0]))
    return jnp.eye(4, dtype=pose.dtype).at[:3, :3].set(rotation).at[:2, 3].set(pose[1:])


def exp_origin_jacobian(xi: Array) -> Array:
    """Map exponential coordinate rates to motion at the transformed origin.

    The angular rows give angular velocity, and the linear rows give the
    derivative of the translated origin. A spatial twist instead measures
    linear velocity at the parent origin.

    Args:
        xi: Angular then linear exponential coordinates of shape (6,).

    Returns:
        Six by six map to angular velocity and translation rate, both in
        parent axes. The linear rows differentiate the position directly.
    """
    return exp_motion(xi, jnp.eye(6, dtype=xi.dtype), None)[1]


def exp_motion(
    xi: Array, directions: Array, acceleration: Array | None
) -> tuple[Array, Array, Array]:
    """Evaluate a spatial increment and its differential at the displaced origin.

    Args:
        xi: Angular and linear exponential coordinates.
        directions: Rates by column. The last column is the time direction
            when acceleration is supplied.
        acceleration: Second time derivative of xi, or mixed accelerations
            pairing each preceding column with the final rate. None for rates only.

    Returns:
        Pose, angular and origin velocity columns, and angular and origin
        bias acceleration in parent axes.
    """
    w, u = xi[:3], xi[3:]
    dw, du = directions[:3], directions[3:]
    b, c, db, dc, ddb, ddc = translation_coefficients(w @ w)
    spin = so3.skew(w)
    square = jnp.outer(w, w) - (w @ w) * jnp.eye(3, dtype=w.dtype)
    identity = jnp.eye(3, dtype=xi.dtype)
    rotation_map = identity + b * spin + c * square
    first = jnp.cross(w, u)
    second = jnp.cross(w, first)
    # Differentiate J(w) u with respect to w at fixed u.
    translation_map = (
        -b * so3.skew(u)
        - c * (so3.skew(first) + jnp.outer(u, w) - (w @ u) * identity)
        + 2 * jnp.outer(db * first + dc * second, w)
    )
    # Apply the two blocks directly to each velocity column.
    angular = motion_matrix_product(rotation_map, dw)
    linear = motion_matrix_product(translation_map, dw) + motion_matrix_product(
        rotation_map, du
    )
    if xi.dtype == jnp.float32:
        # Use the same evaluation order as forward kinematics. A small
        # pose discrepancy can dominate the solution on coupled branches.
        pose = exp(xi)
    else:
        # Reuse the coefficients and cross products already evaluated above.
        rotation = identity + (1 - c * (w @ w)) * spin + b * square
        translation = u + b * first + c * second
        pose = jnp.block(
            [
                [rotation, translation[:, None]],
                [jnp.array([[0, 0, 0, 1]], dtype=xi.dtype)],
            ]
        )
    bias = jnp.zeros_like(xi)
    if acceleration is not None:
        angular_velocity, linear_velocity = dw[:, -1], du[:, -1]

        def mixed_bias(direction: Array, mixed_acceleration: Array) -> Array:
            """Apply the symmetric bilinear form of the convective acceleration.

            Args:
                direction: Angular and linear coordinate rate.
                mixed_acceleration: Mixed second derivative of the increment.

            Returns:
                Angular and linear bias paired with the physical rate.
            """
            angular_rate, linear_rate = direction[:3], direction[3:]
            curvature = 2 * (angular_velocity @ angular_rate)

            def change(delta: Array, vector: Array) -> Array:
                """Apply the change of the rotation Jacobian to a vector.

                Args:
                    delta: Angular coordinate direction.
                    vector: Angular or linear rate.

                Returns:
                    Contribution in parent axes.
                """
                a = jnp.cross(w, vector)
                da = jnp.cross(delta, vector)
                return (
                    b * da
                    + c * (jnp.cross(delta, a) + jnp.cross(w, da))
                    + 2 * (w @ delta) * (db * a + dc * jnp.cross(w, a))
                )

            def mixed_translation(left: Array, right: Array) -> Array:
                """Differentiate the two skew products in the translation.

                Args:
                    left: Direction of the coefficient derivative.
                    right: Direction of the skew derivative.

                Returns:
                    Ordered part of the mixed derivative.
                """
                delta = jnp.cross(right, u)
                return 2 * (w @ left) * (
                    db * delta + dc * (jnp.cross(right, first) + jnp.cross(w, delta))
                ) + c * jnp.cross(left, delta)

            product = 4 * (w @ angular_velocity) * (w @ angular_rate)
            second_change = (
                (ddb * product + db * curvature) * first
                + (ddc * product + dc * curvature) * second
                + mixed_translation(angular_velocity, angular_rate)
                + mixed_translation(angular_rate, angular_velocity)
            )
            return jnp.concatenate(
                (
                    rotation_map @ mixed_acceleration[:3]
                    + 0.5
                    * (
                        change(angular_velocity, angular_rate)
                        + change(angular_rate, angular_velocity)
                    ),
                    translation_map @ mixed_acceleration[:3]
                    + rotation_map @ mixed_acceleration[3:]
                    + change(angular_velocity, linear_rate)
                    + change(angular_rate, linear_velocity)
                    + second_change,
                )
            )

        if acceleration.ndim == 1:
            bias = mixed_bias(directions[:, -1], acceleration)
        else:
            bias = jax.vmap(mixed_bias, 1, 1)(directions[:, :-1], acceleration)
    return pose, jnp.concatenate((angular, linear)), bias
