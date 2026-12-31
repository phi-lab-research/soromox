# ruff: noqa: UP018
"""Spatial Lie algebra operations shared by Warp dynamics and kinematics.

The implementation applies ``ad`` polynomials directly to spatial vectors
to evaluate left Jacobian actions and their derivatives.
"""

from __future__ import annotations

import warp as wp

from ..spatial import Vec6d, angular_part, linear_part
from . import so2, so3
from .jacobian_coefficients import (
    forward_coefficients,
    spatial_left_jacobian_derivatives,
)
from .so3 import _rotation_entry

SPATIAL_DIM = 6

wp.set_module_options({"enable_backward": False})


@wp.func
def _ad_action(left: Vec6d, right: Vec6d) -> Vec6d:
    """Apply the SE(3) Lie bracket without forming a dense matrix.

    Args:
        left: Left spatial twist in angular-linear ordering.
        right: Right spatial twist in angular-linear ordering.

    Returns:
        The six-dimensional bracket ``ad(left) @ right``.
    """
    left_omega = wp.vec3d(left[0], left[1], left[2])
    left_linear = wp.vec3d(left[3], left[4], left[5])
    right_omega = wp.vec3d(right[0], right[1], right[2])
    right_linear = wp.vec3d(right[3], right[4], right[5])
    angular = wp.cross(left_omega, right_omega)
    linear = wp.cross(left_linear, right_omega) + wp.cross(left_omega, right_linear)
    return Vec6d(
        angular[0],
        angular[1],
        angular[2],
        linear[0],
        linear[1],
        linear[2],
    )


@wp.func
def _angular_dot(a: Vec6d, b: Vec6d) -> wp.float64:
    """Dot product of the angular components of two twists.

    Args:
        a: First spatial twist in angular then linear order.
        b: Second twist in the same order.

    Returns:
        Dot product of the two angular parts.
    """
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@wp.func
def _angular_linear_dot(a: Vec6d, b: Vec6d) -> wp.float64:
    """Dot the angular part of a with the linear part of b.

    Args:
        a: Twist supplying the angular part.
        b: Twist supplying the linear part.

    Returns:
        Dot product of the first three components of ``a`` and last three of ``b``.
    """
    return a[0] * b[3] + a[1] * b[4] + a[2] * b[5]


@wp.func
def _reduced_action(
    first_power: Vec6d, second_power: Vec6d, weights: wp.vec4d
) -> Vec6d:
    """Combine two adjoint powers and the lower block correction.

    Args:
        first_power: First adjoint action on a vector, or its derivative.
        second_power: Second adjoint action on the same vector, or its derivative.
        weights: Two action weights followed by two linear block corrections.

    Returns:
        Weighted spatial vector with the correction applied to its linear part.
    """
    result = weights[0] * first_power + weights[1] * second_power
    for i in range(3):
        result[i + 3] += weights[2] * first_power[i] + weights[3] * second_power[i]
    return result


@wp.func
def _reduced_weights(
    angle_sq: wp.float64, twice_angular_linear_dot: wp.float64, coefficients: wp.vec4d
) -> wp.vec4d:
    """Reduce the third and fourth powers of the spatial adjoint.

    For A = ad(xi), x = omega · omega and k = 2 omega · v, the identity
    A³ = -x A - k L A also gives A⁴ by multiplication with A. The matrix
    L copies the angular block into the linear block and zeros the rest.

    Args:
        angle_sq: Square of the rotation angle measured in radians.
        twice_angular_linear_dot: Twice the dot product of the angular and linear parts
            of the twist.
        coefficients: Factors of A through A⁴ in the left Jacobian or its derivative.

    Returns:
        Weights for A, A², L A and L A², in that order.
    """
    return wp.vec4d(
        coefficients[0] - angle_sq * coefficients[2],
        coefficients[1] - angle_sq * coefficients[3],
        -twice_angular_linear_dot * coefficients[2],
        -twice_angular_linear_dot * coefficients[3],
    )


@wp.func
def left_jacobian_action(xi: Vec6d, value: Vec6d, coefficients: wp.vec4d) -> Vec6d:
    """Apply the SE(3) left Jacobian to a spatial vector.

    Args:
        xi: Spatial exponential coordinate.
        value: Spatial vector to transform.
        coefficients: Polynomial coefficients from the spatial left Jacobian.

    Returns:
        Left Jacobian action on ``value``.
    """
    x = _angular_dot(xi, xi)
    k = wp.float64(2.0) * _angular_linear_dot(xi, xi)
    p = _ad_action(xi, value)
    q = _ad_action(xi, p)
    return value + _reduced_action(p, q, _reduced_weights(x, k, coefficients))


@wp.func
def left_jacobian_action_derivative(
    xi: Vec6d,
    xi_dot: Vec6d,
    value: Vec6d,
    value_dot: Vec6d,
    coefficients: wp.vec4d,
    coefficient_rates: wp.vec4d,
) -> Vec6d:
    """Evaluate the total derivative of a left Jacobian action.

    Args:
        xi: Spatial exponential coordinate.
        xi_dot: Directional derivative of ``xi``.
        value: Spatial vector acted on by the left Jacobian.
        value_dot: Directional derivative of ``value``.
        coefficients: Left Jacobian polynomial coefficients.
        coefficient_rates: Directional derivatives of the coefficients.

    Returns:
        Directional derivative of ``J_l(xi) @ value``.
    """
    x = _angular_dot(xi, xi)
    k = wp.float64(2.0) * _angular_linear_dot(xi, xi)
    dx = wp.float64(2.0) * _angular_dot(xi, xi_dot)
    dk = wp.float64(2.0) * (
        _angular_linear_dot(xi_dot, xi) + _angular_linear_dot(xi, xi_dot)
    )
    weights = _reduced_weights(x, k, coefficients)
    dweights = _reduced_weights(x, k, coefficient_rates) - wp.vec4d(
        dx * coefficients[2],
        dx * coefficients[3],
        dk * coefficients[2],
        dk * coefficients[3],
    )
    p = _ad_action(xi, value)
    q = _ad_action(xi, p)
    dp = _ad_action(xi_dot, value) + _ad_action(xi, value_dot)
    dq = _ad_action(xi_dot, p) + _ad_action(xi, dp)
    return (
        value_dot + _reduced_action(dp, dq, weights) + _reduced_action(p, q, dweights)
    )


@wp.func
def spatial_acceleration(
    xi: Vec6d, xi_dot: Vec6d, xi_ddot: Vec6d, coefficients: wp.vec4d
) -> Vec6d:
    """Differentiate the spatial twist of an SE(3) exponential.

    Args:
        xi: Spatial exponential coordinates in angular first order.
        xi_dot: First time derivative of xi.
        xi_ddot: Second time derivative of xi.
        coefficients: Polynomial coefficients of the SE(3) left Jacobian.

    Returns:
        Time derivative of J_l(xi) @ xi_dot in angular first spatial order.
    """
    coefficient_rates = spatial_left_jacobian_derivatives(_angular_dot(xi, xi)) * (
        wp.float64(2.0) * _angular_dot(xi, xi_dot)
    )
    return left_jacobian_action_derivative(
        xi, xi_dot, xi_dot, xi_ddot, coefficients, coefficient_rates
    )


@wp.func
def _translation(
    omega: wp.vec3d,
    linear: wp.vec3d,
    exponential_coefficients: wp.vec3d,
) -> wp.vec3d:
    """Evaluate the translational component of an SE(3) exponential.

    Args:
        omega: Rotational exponential coordinate.
        linear: Translational exponential coordinate.
        exponential_coefficients: Stable ``(sinc, cosc, tanc)`` coefficients.

    Returns:
        Translation of the resulting homogeneous transformation.
    """
    omega_cross_linear = wp.cross(omega, linear)
    omega_cross_squared_linear = wp.cross(omega, omega_cross_linear)
    return (
        linear
        + exponential_coefficients[1] * omega_cross_linear
        + exponential_coefficients[2] * omega_cross_squared_linear
    )


@wp.func
def exp(xi: Vec6d) -> wp.mat44d:
    """Evaluate the homogeneous SE(3) exponential of a spatial coordinate.

    The final three entries are twist coordinates integrated through the
    ``SE(3)`` left Jacobian, not direct pose-translation coordinates.

    Args:
        xi: Angular-linear exponential coordinate.

    Returns:
        Homogeneous transform ``exp(xi)``.
    """
    omega = angular_part(xi)
    linear = linear_part(xi)
    angle_sq = wp.dot(omega, omega)
    exponential_coefficients = forward_coefficients(angle_sq)
    translation = _translation(omega, linear, exponential_coefficients)
    transform = wp.mat44d()
    for row in range(3):
        for column in range(3):
            transform[row, column] = _rotation_entry(
                omega,
                angle_sq,
                exponential_coefficients,
                row,
                column,
            )
        transform[row, 3] = translation[row]
    transform[3, 3] = wp.float64(1.0)
    return transform


@wp.func
def _adjoint_inverse_entry(
    omega: wp.vec3d,
    translation: wp.vec3d,
    angle_sq: wp.float64,
    exponential_coefficients: wp.vec3d,
    row: int,
    column: int,
) -> wp.float64:
    """Evaluate one entry of an inverse SE(3) adjoint matrix.

    Args:
        omega: Rotational exponential coordinate.
        translation: Translation of the SE(3) transformation.
        angle_sq: Squared norm of ``omega``.
        exponential_coefficients: Stable ``(sinc, cosc, tanc)`` coefficients.
        row: Adjoint row index.
        column: Adjoint column index.

    Returns:
        The selected inverse-adjoint entry.
    """
    value = wp.float64(0.0)
    if row < 3 and column < 3:
        value = _rotation_entry(omega, angle_sq, exponential_coefficients, column, row)
    elif row >= 3 and column >= 3:
        value = _rotation_entry(
            omega,
            angle_sq,
            exponential_coefficients,
            column - 3,
            row - 3,
        )
    elif row >= 3 and column < 3:
        local_row = row - 3
        for k in range(3):
            skew = wp.float64(0.0)
            if k == 0 and column == 1:
                skew = -translation[2]
            elif k == 0 and column == 2:
                skew = translation[1]
            elif k == 1 and column == 0:
                skew = translation[2]
            elif k == 1 and column == 2:
                skew = -translation[0]
            elif k == 2 and column == 0:
                skew = -translation[1]
            elif k == 2 and column == 1:
                skew = translation[0]
            value -= (
                _rotation_entry(
                    omega,
                    angle_sq,
                    exponential_coefficients,
                    k,
                    local_row,
                )
                * skew
            )
    return value


@wp.func
def _adjoint_inverse_action(
    omega: wp.vec3d,
    translation: wp.vec3d,
    angle_sq: wp.float64,
    exponential_coefficients: wp.vec3d,
    value: Vec6d,
) -> Vec6d:
    """Apply an inverse SE(3) adjoint without materializing the matrix.

    Args:
        omega: Rotational exponential coordinate.
        translation: Translation of the SE(3) transformation.
        angle_sq: Squared norm of ``omega``.
        exponential_coefficients: Stable ``(sinc, cosc, tanc)`` coefficients.
        value: Spatial vector to transform.

    Returns:
        Inverse-adjoint action on ``value``.
    """
    result = Vec6d()
    for row in range(SPATIAL_DIM):
        row_value = wp.float64(0.0)
        for column in range(SPATIAL_DIM):
            row_value += (
                _adjoint_inverse_entry(
                    omega,
                    translation,
                    angle_sq,
                    exponential_coefficients,
                    row,
                    column,
                )
                * value[column]
            )
        result[row] = row_value
    return result


@wp.func
def _adjoint_inverse_transpose_action(
    omega: wp.vec3d,
    translation: wp.vec3d,
    angle_sq: wp.float64,
    exponential_coefficients: wp.vec3d,
    value: Vec6d,
) -> Vec6d:
    """Apply a transposed inverse SE(3) adjoint without a matrix.

    This is the cotangent counterpart of :func:`_adjoint_inverse_action` and
    is shared by matrix-free spatial VJPs.

    Args:
        omega: Rotational exponential coordinate.
        translation: Translation of the SE(3) transformation.
        angle_sq: Squared norm of ``omega``.
        exponential_coefficients: Stable ``(sinc, cosc, tanc)`` coefficients.
        value: Spatial cotangent to transform.

    Returns:
        Transposed inverse-adjoint action on ``value``.
    """

    result = Vec6d()
    for column in range(SPATIAL_DIM):
        column_value = wp.float64(0.0)
        for row in range(SPATIAL_DIM):
            column_value += (
                _adjoint_inverse_entry(
                    omega,
                    translation,
                    angle_sq,
                    exponential_coefficients,
                    row,
                    column,
                )
                * value[row]
            )
        result[column] = column_value
    return result


@wp.func
def rotation(transform: wp.mat44d) -> wp.mat33d:
    """Read a rotation from a homogeneous transform.

    Args:
        transform: Homogeneous transform.

    Returns:
        Upper left rotation matrix.
    """
    return wp.mat33d(
        transform[0, 0],
        transform[0, 1],
        transform[0, 2],
        transform[1, 0],
        transform[1, 1],
        transform[1, 2],
        transform[2, 0],
        transform[2, 1],
        transform[2, 2],
    )


@wp.func
def from_planar_pose(pose: wp.vec3d) -> wp.mat44d:
    """Embed a planar pose in the spatial xy plane.

    Args:
        pose: Heading in radians and Cartesian x and y displacement in meters.

    Returns:
        4 by 4 homogeneous transform that preserves the z coordinate.
    """
    rotation = so3.from_planar_rotation(so2.exp(pose[0]))
    transform = wp.mat44d()
    for i in range(3):
        for j in range(3):
            transform[i, j] = rotation[i, j]
    transform[0, 3] = pose[1]
    transform[1, 3] = pose[2]
    transform[3, 3] = wp.float64(1.0)
    return transform
