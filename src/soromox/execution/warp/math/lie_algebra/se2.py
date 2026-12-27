# ruff: noqa: UP018
"""Planar transformations in spatial coordinates."""

import warp as wp

from ..spatial import Vec6d
from . import so2
from .jacobian_coefficients import (
    forward_coefficients,
    planar_left_jacobian_derivatives,
)


@wp.func
def exp(xi: wp.vec3d) -> wp.mat44d:
    """Map planar exponential coordinates to a homogeneous transform.

    Args:
        xi: Rotation in radians and translations in meters in z, x, y order.

    Returns:
        Embedded planar exponential.
    """
    angle = xi[0]
    coefficients = forward_coefficients(angle * angle)
    a = coefficients[0]
    b = angle * coefficients[1]
    rotation = so2.exp(angle)
    transform = wp.mat44d()
    for i in range(3):
        for j in range(3):
            transform[i, j] = rotation[i, j]
    transform[0, 3] = a * xi[1] - b * xi[2]
    transform[1, 3] = b * xi[1] + a * xi[2]
    transform[3, 3] = wp.float64(1.0)
    return transform


@wp.func
def _bracket_translation(left: Vec6d, right: Vec6d) -> tuple[wp.float64, wp.float64]:
    """Compute the two nonzero components of the planar Lie bracket.

    Args:
        left: First embedded planar twist.
        right: Second embedded planar twist.

    Returns:
        Linear x and y components of the bracket.
    """
    return right[2] * left[4] - left[2] * right[4], left[2] * right[3] - right[
        2
    ] * left[3]


@wp.func
def left_jacobian_action(xi: Vec6d, value: Vec6d, coefficients: wp.vec3d) -> Vec6d:
    """Apply the SE(2) left Jacobian in the local xy plane.

    Args:
        xi: Exponential coordinates embedded in angular z and linear x, y slots.
        value: Planar variation in the same angular first order.
        coefficients: Sinc, cosc and tanc evaluated at the rotation angle.

    Returns:
        Spatial vector J_l(xi) @ value with zero out of plane components.
    """
    x, y = _bracket_translation(xi, value)
    result = Vec6d()
    result[2] = value[2]
    result[3] = value[3] + coefficients[1] * x - coefficients[2] * xi[2] * y
    result[4] = value[4] + coefficients[1] * y + coefficients[2] * xi[2] * x
    return result


@wp.func
def _apply_coefficient_rates(
    xi: Vec6d,
    xi_dot: Vec6d,
    value: Vec6d,
    value_dot: Vec6d,
    coefficients: wp.vec3d,
    coefficient_rates: wp.vec2d,
) -> Vec6d:
    """Compute the common terms in the action derivative and acceleration.

    Args:
        xi: Embedded planar exponential coordinates.
        xi_dot: Rate of the exponential coordinates.
        value: Embedded planar vector acted on by the Jacobian.
        value_dot: Rate of that vector.
        coefficients: Sinc, cosc and tanc.
        coefficient_rates: Rates of cosc and tanc, in that order.

    Returns:
        Contribution from the vector and scalar coefficient rates. The
        remaining bracket of xi_dot and value vanishes for spatial acceleration.
    """
    result = left_jacobian_action(xi, value_dot, coefficients)
    x, y = _bracket_translation(xi, value)
    angle_tanc_rate = coefficient_rates[1] * xi[2] + coefficients[2] * xi_dot[2]
    result[3] += coefficient_rates[0] * x - angle_tanc_rate * y
    result[4] += coefficient_rates[0] * y + angle_tanc_rate * x
    return result


@wp.func
def left_jacobian_action_derivative(
    xi: Vec6d,
    xi_dot: Vec6d,
    value: Vec6d,
    value_dot: Vec6d,
    coefficients: wp.vec3d,
    coefficient_rates: wp.vec2d,
) -> Vec6d:
    """Differentiate the full SE(2) left Jacobian action.

    Args:
        xi: Exponential coordinates embedded in angular z and linear x, y slots.
        xi_dot: Directional derivative of xi.
        value: Embedded planar vector acted on by the Jacobian.
        value_dot: Directional derivative of value.
        coefficients: Sinc, cosc and tanc.
        coefficient_rates: Directional derivatives of cosc and tanc.

    Returns:
        Spatial vector J_l_dot @ value + J_l @ value_dot.
    """
    result = _apply_coefficient_rates(
        xi, xi_dot, value, value_dot, coefficients, coefficient_rates
    )
    x, y = _bracket_translation(xi_dot, value)
    result[3] += coefficients[1] * x - coefficients[2] * xi[2] * y
    result[4] += coefficients[1] * y + coefficients[2] * xi[2] * x
    return result


@wp.func
def spatial_acceleration(
    xi: Vec6d, xi_dot: Vec6d, xi_ddot: Vec6d, coefficients: wp.vec3d
) -> Vec6d:
    """Differentiate the spatial twist of a planar exponential.

    Args:
        xi: Exponential coordinates embedded in angular z and linear x, y slots.
        xi_dot: First time derivative of xi.
        xi_ddot: Second time derivative of xi.
        coefficients: Sinc, cosc and tanc.

    Returns:
        Time derivative of J_l(xi) @ xi_dot in angular first spatial order.
    """
    coefficient_rates = planar_left_jacobian_derivatives(xi[2], coefficients) * (
        wp.float64(2.0) * xi[2] * xi_dot[2]
    )
    # The bracket of xi_dot with itself is zero.
    return _apply_coefficient_rates(
        xi, xi_dot, xi_dot, xi_ddot, coefficients, coefficient_rates
    )
