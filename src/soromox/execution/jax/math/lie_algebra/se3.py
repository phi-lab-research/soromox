"""Rigid transformations from angular and linear exponential coordinates."""

import jax.numpy as jnp
from jax import Array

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
        acceleration: Second time derivative of xi or None for columns only.

    Returns:
        Pose, angular and origin velocity columns, and angular and origin
        bias acceleration in parent axes.
    """
    w, u = xi[:3], xi[3:]
    dw, du = directions[:3], directions[3:]
    b, c, db, dc, ddb, ddc = translation_coefficients(w @ w)
    spin = so3.skew(w)
    square = spin @ spin
    identity = jnp.eye(3, dtype=xi.dtype)
    rotation_map = identity + b * spin + c * square
    first = spin @ u
    second = spin @ first
    # Differentiate J(w) u with respect to w at fixed u.
    translation_map = (
        -b * so3.skew(u)
        - c * (so3.skew(first) + spin @ so3.skew(u))
        + 2 * jnp.outer(db * first + dc * second, w)
    )
    jacobian = jnp.block(
        [[rotation_map, jnp.zeros_like(rotation_map)], [translation_map, rotation_map]]
    )
    bias = jnp.zeros_like(xi)
    if acceleration is not None:
        rate = dw[:, -1]
        rate_spin = so3.skew(rate)
        rate_square = rate_spin @ spin + spin @ rate_spin
        speed = 2 * (w @ rate)
        curvature = 2 * (rate @ rate)
        # Separate the quadratic term from the linear action on xi''.
        change = b * rate_spin + c * rate_square + speed * (db * spin + dc * square)
        second_change = (
            (ddb * speed**2 + db * curvature) * first
            + (ddc * speed**2 + dc * curvature) * second
            + 2 * speed * ((db * rate_spin + dc * rate_square) @ u)
            + 2 * c * (rate_spin @ (rate_spin @ u))
        )
        bias = jnp.concatenate(
            (
                rotation_map @ acceleration[:3] + change @ rate,
                translation_map @ acceleration[:3]
                + rotation_map @ acceleration[3:]
                + 2 * (change @ du[:, -1])
                + second_change,
            )
        )
    return exp(xi), jacobian @ directions, bias
