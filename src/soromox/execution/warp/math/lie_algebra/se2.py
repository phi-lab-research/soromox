# ruff: noqa: UP018
"""Planar rigid motions in angular z, linear x and linear y order."""

import warp as wp

from . import so2
from .jacobian_coefficients import (
    forward_coefficients,
    planar_left_jacobian_derivatives,
)


@wp.func
def exp_pose(xi: wp.vec3d) -> wp.vec3d:
    """Map planar exponential coordinates to a compact pose.

    Args:
        xi: Rotation and two linear exponential coordinates.

    Returns:
        Angle in radians followed by x and y displacement in meters.
    """
    angle = xi[0]
    coefficients = forward_coefficients(angle * angle)
    a = coefficients[0]
    b = angle * coefficients[1]
    return wp.vec3d(angle, a * xi[1] - b * xi[2], b * xi[1] + a * xi[2])


@wp.func
def exp(xi: wp.vec3d) -> wp.mat33d:
    """Compute the SE(2) exponential.

    Args:
        xi: Rotation and two linear exponential coordinates.

    Returns:
        3 by 3 homogeneous planar transform.
    """
    pose = exp_pose(xi)
    rotation = so2.exp(pose[0])
    return wp.mat33d(
        rotation[0, 0],
        rotation[0, 1],
        pose[1],
        rotation[1, 0],
        rotation[1, 1],
        pose[2],
        wp.float64(0.0),
        wp.float64(0.0),
        wp.float64(1.0),
    )


@wp.func
def _bracket_translation(
    left: wp.vec3d, right: wp.vec3d
) -> tuple[wp.float64, wp.float64]:
    """Compute the two nonzero components of the planar Lie bracket.

    Args:
        left: First planar twist.
        right: Second planar twist.

    Returns:
        Linear x and y components of the bracket.
    """
    return right[0] * left[2] - left[0] * right[2], left[0] * right[1] - right[
        0
    ] * left[1]


@wp.func
def bracket(left: wp.vec3d, right: wp.vec3d) -> wp.vec3d:
    """Compute the Lie bracket of two planar twists.

    Args:
        left: First twist.
        right: Second twist.

    Returns:
        Angular z and linear xy components.
    """
    x, y = _bracket_translation(left, right)
    return wp.vec3d(wp.float64(0.0), x, y)


@wp.func
def left_jacobian_action(
    xi: wp.vec3d, value: wp.vec3d, coefficients: wp.vec3d
) -> wp.vec3d:
    """Apply the SE(2) left Jacobian in the local xy plane.

    Args:
        xi: Exponential coordinates in angular z, linear x and linear y order.
        value: Planar variation in the same angular first order.
        coefficients: Sinc, cosc and tanc evaluated at the rotation angle.

    Returns:
        Planar twist J_l(xi) @ value.
    """
    x, y = _bracket_translation(xi, value)
    result = wp.vec3d()
    result[0] = value[0]
    result[1] = value[1] + coefficients[1] * x - coefficients[2] * xi[0] * y
    result[2] = value[2] + coefficients[1] * y + coefficients[2] * xi[0] * x
    return result


@wp.func
def _apply_coefficient_rates(
    xi: wp.vec3d,
    xi_dot: wp.vec3d,
    value: wp.vec3d,
    value_dot: wp.vec3d,
    coefficients: wp.vec3d,
    coefficient_rates: wp.vec2d,
) -> wp.vec3d:
    """Compute the common terms in the action derivative and acceleration.

    Args:
        xi: Planar exponential coordinates.
        xi_dot: Rate of the exponential coordinates.
        value: Planar vector acted on by the Jacobian.
        value_dot: Rate of that vector.
        coefficients: Sinc, cosc and tanc.
        coefficient_rates: Rates of cosc and tanc, in that order.

    Returns:
        Contribution from the vector and scalar coefficient rates. The
        remaining bracket of xi_dot and value vanishes for spatial acceleration.
    """
    result = left_jacobian_action(xi, value_dot, coefficients)
    x, y = _bracket_translation(xi, value)
    angle_tanc_rate = coefficient_rates[1] * xi[0] + coefficients[2] * xi_dot[0]
    result[1] += coefficient_rates[0] * x - angle_tanc_rate * y
    result[2] += coefficient_rates[0] * y + angle_tanc_rate * x
    return result


@wp.func
def left_jacobian_action_derivative(
    xi: wp.vec3d,
    xi_dot: wp.vec3d,
    value: wp.vec3d,
    value_dot: wp.vec3d,
    coefficients: wp.vec3d,
    coefficient_rates: wp.vec2d,
) -> wp.vec3d:
    """Differentiate the full SE(2) left Jacobian action.

    Args:
        xi: Exponential coordinates in angular z, linear x and linear y order.
        xi_dot: Directional derivative of xi.
        value: Planar vector acted on by the Jacobian.
        value_dot: Directional derivative of value.
        coefficients: Sinc, cosc and tanc.
        coefficient_rates: Directional derivatives of cosc and tanc.

    Returns:
        Planar vector J_l_dot @ value + J_l @ value_dot.
    """
    result = _apply_coefficient_rates(
        xi, xi_dot, value, value_dot, coefficients, coefficient_rates
    )
    x, y = _bracket_translation(xi_dot, value)
    result[1] += coefficients[1] * x - coefficients[2] * xi[0] * y
    result[2] += coefficients[1] * y + coefficients[2] * xi[0] * x
    return result


@wp.func
def spatial_acceleration(
    xi: wp.vec3d, xi_dot: wp.vec3d, xi_ddot: wp.vec3d, coefficients: wp.vec3d
) -> wp.vec3d:
    """Differentiate the spatial twist of a planar exponential.

    Args:
        xi: Exponential coordinates in angular z, linear x and linear y order.
        xi_dot: First time derivative of xi.
        xi_ddot: Second time derivative of xi.
        coefficients: Sinc, cosc and tanc.

    Returns:
        Time derivative of J_l(xi) @ xi_dot in angular first planar order.
    """
    coefficient_rates = planar_left_jacobian_derivatives(xi[0], coefficients) * (
        wp.float64(2.0) * xi[0] * xi_dot[0]
    )
    # The bracket of xi_dot with itself is zero.
    return _apply_coefficient_rates(
        xi, xi_dot, xi_dot, xi_ddot, coefficients, coefficient_rates
    )
