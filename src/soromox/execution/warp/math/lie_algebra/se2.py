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
    """Integrate constant planar strain.

    Args:
        xi: Rotation and linear strain increments in z, x, y order.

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
def tangent(xi: Vec6d, delta: Vec6d, c: wp.vec3d) -> Vec6d:
    """Evaluate the left Jacobian in the local plane and lift the result.

    Args:
        xi: Angular first spatial coordinates with active z, x and y entries.
        delta: Variation of exponential coordinates.
        c: Sinc, cosc and tanc coefficients.

    Returns:
        Spatial twist with angular z and linear x and y components.
    """
    x = delta[2] * xi[4] - xi[2] * delta[4]
    y = xi[2] * delta[3] - delta[2] * xi[3]
    result = Vec6d()
    result[2] = delta[2]
    result[3] = delta[3] + c[1] * x - c[2] * xi[2] * y
    result[4] = delta[4] + c[1] * y + c[2] * xi[2] * x
    return result


@wp.func
def bias(xi: Vec6d, rate: Vec6d, acc: Vec6d, c: wp.vec3d) -> Vec6d:
    """Differentiate the left Jacobian action in the local plane.

    Args:
        xi: Angular first spatial coordinates with active z, x and y entries.
        rate: Time derivative of exponential coordinates.
        acc: Second derivative at zero generalized acceleration.
        c: Sinc, cosc and tanc coefficients.

    Returns:
        Spatial acceleration with angular z and linear x and y components.
    """
    result = tangent(xi, acc, c)
    dc = planar_left_jacobian_derivatives(xi[2], c) * (
        wp.float64(2.0) * xi[2] * rate[2]
    )
    x = rate[2] * xi[4] - xi[2] * rate[4]
    y = xi[2] * rate[3] - rate[2] * xi[3]
    db = dc[1] * xi[2] + c[2] * rate[2]
    result[3] += dc[0] * x - db * y
    result[4] += dc[0] * y + db * x
    return result
