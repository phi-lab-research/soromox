"""Spatial operations for numeric arrays and scalar expressions."""

from math import factorial

import numpy as np

from .elementary import cos, positive, sin, sqrt, step
from .graph import Scalar


def rotation_coefficients(x: Scalar) -> list[Scalar]:
    """Evaluate the three SE(3) coefficients smoothly at zero rotation.

    Args:
        x: Squared rotation angle.

    Returns:
        Coefficients of the skew matrix in the rotation, its square in
        the rotation and its square in the translation Jacobian, in order.
    """
    delta = x - 0.25
    regular = step(delta)
    angle = sqrt(0.25 + positive(delta))
    small = x - positive(delta)
    result = []
    for n, value in enumerate(
        (
            sin(angle) / angle,
            (1 - cos(angle)) / angle**2,
            (angle - sin(angle)) / angle**3,
        ),
        1,
    ):
        poly = 0.0
        for k in reversed(range(10)):
            poly = poly * (-small) + 1 / factorial(2 * k + n)
        result.append(poly + (value - poly) * regular)
    return result


def exp_se3(xi: np.ndarray) -> np.ndarray:
    """Evaluate a rigid transform from exponential coordinates.

    Args:
        xi: Rotation vector in radians followed by three translation
            coordinates in meters, expressed in the same frame.

    Returns:
        Homogeneous transform as a 4 by 4 array.
    """
    x, y, z = xi[:3]
    a, b, c = rotation_coefficients(x * x + y * y + z * z)
    skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], object)
    square = skew @ skew
    pose = np.eye(4, dtype=object)
    pose[:3, :3] += skew * a + square * b
    pose[:3, 3] = (np.eye(3) + skew * b + square * c) @ xi[3:]
    return pose


def cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute a three dimensional cross product.

    Args:
        a: Left vector.
        b: Right vector.

    Returns:
        Cross product in the input frame.
    """
    return np.array(
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ],
        object,
    )
