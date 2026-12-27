# ruff: noqa: UP018
"""Planar transformations in spatial coordinates."""

import warp as wp

from . import so2
from .jacobian_coefficients import forward_coefficients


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
