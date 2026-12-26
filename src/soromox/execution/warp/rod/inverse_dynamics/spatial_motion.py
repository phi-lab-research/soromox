"""SE(3) operations shared by point and cell inverse dynamics derivatives."""

from typing import Any

import warp as wp

from ...common.floating_base import (
    _root_gravity,
    _root_motion,
    _root_rotation_direction,
)
from ...common.lie_algebra.jacobian_coefficients import (
    spatial_left_jacobian_coefficients,
    spatial_left_jacobian_derivatives,
)
from ...common.se3 import (
    Vec6d,
    _ad_action,
    _angular_dot,
    _exponential_blocks,
    _left_action,
    _left_total_derivative_action,
)
from ...common.spatial import _load_spatial_vector, _rotate_spatial_vector, _swap_halves

wp.set_module_options({"enable_backward": False})


@wp.func
def root_state(data: Any, state: int, rotation: wp.mat33d):
    """Combine world acceleration and gravity before applying the rotating frame bias."""
    velocity, bias = _root_motion(rotation, data.v, state)
    rotated = _rotate_spatial_vector(
        rotation, _load_spatial_vector(data.a, state)
    ) - _root_gravity(rotation, data.gravity)
    return velocity, rotated, bias


@wp.func
def root_state_direction(
    data: Any,
    state: int,
    row: int,
    rotation: wp.mat33d,
    velocity: Vec6d,
    rotated: Vec6d,
):
    """Differentiate the world to body transformation and the moving frame bias."""
    angle = _root_rotation_direction(data.q, data.dq, state, row)
    dv = _rotate_spatial_vector(
        rotation, _load_spatial_vector(data.dv, row)
    ) - _ad_action(angle, velocity)
    da = _rotate_spatial_vector(
        rotation, _load_spatial_vector(data.da, row)
    ) - _ad_action(angle, rotated)
    omega = wp.vec3d(velocity[0], velocity[1], velocity[2])
    linear = wp.vec3d(velocity[3], velocity[4], velocity[5])
    domega = wp.vec3d(dv[0], dv[1], dv[2])
    dlinear = wp.vec3d(dv[3], dv[4], dv[5])
    dbias = wp.cross(linear, domega) - wp.cross(omega, dlinear)
    for k in range(3):
        da[k + 3] += dbias[k]
    return angle, dv, da


@wp.func
def local_motion(omega: Vec6d, omega_dot: Vec6d, omega_ddot: Vec6d):
    """Evaluate the inverse transport and local motion from an integrated twist."""
    angle_sq = _angular_dot(omega, omega)
    c = spatial_left_jacobian_coefficients(angle_sq)
    dc = (
        wp.float64(2.0)
        * _angular_dot(omega, omega_dot)
        * spatial_left_jacobian_derivatives(angle_sq)
    )
    rotation, translation = _exponential_blocks(omega)
    velocity = _left_action(omega, omega_dot, c)
    acceleration = _left_action(omega, omega_ddot, c) + _left_total_derivative_action(
        omega, omega_dot, omega_dot, Vec6d(), c, dc
    )
    return wp.transpose(rotation), translation, velocity, acceleration


@wp.func
def project_wrench_and_direction(
    omega: Vec6d, domega: Vec6d, wrench: Vec6d, dwrench: Vec6d
):
    """Apply the transpose of the left Jacobian and its product rule via the half swap."""
    angle_sq = _angular_dot(omega, omega)
    c = spatial_left_jacobian_coefficients(angle_sq)
    dc = (
        wp.float64(2.0)
        * _angular_dot(omega, domega)
        * spatial_left_jacobian_derivatives(angle_sq)
    )
    dual = _swap_halves(wrench)
    value = _swap_halves(_left_action(-omega, dual, c))
    tangent = _swap_halves(
        _left_total_derivative_action(
            -omega, -domega, dual, _swap_halves(dwrench), c, dc
        )
    )
    return value, tangent
