"""Rotation coefficients and logarithm for Warp expression graphs."""

from math import factorial

import numpy as np

from ..elementary import cos, positive, sin, sqrt, step
from ..graph import Scalar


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


def log(rotation: np.ndarray) -> np.ndarray:
    """Record the rotation logarithm away from the half turn singularity.

    Args:
        rotation: Numeric or symbolic rotation matrix of shape (3, 3).

    Returns:
        Principal rotation vector in radians for angles below pi.
    """
    vector = (
        np.array(
            [
                rotation[2, 1] - rotation[1, 2],
                rotation[0, 2] - rotation[2, 0],
                rotation[1, 0] - rotation[0, 1],
            ],
            object,
        )
        * 0.5
    )
    # Halve five times so the sine is below 0.1. The asin series then
    # converges at machine precision without a square root at identity.
    cosine = (rotation.trace() - 1) * 0.5
    for _ in range(5):
        cosine = sqrt(0.5 * (1 + cosine))
        vector = vector * (0.5 / cosine)
    squared = vector @ vector
    coefficient = 1.0
    factor = 1.0
    for i in range(1, 10):
        coefficient *= (2 * i - 1) ** 2 / (2 * i * (2 * i + 1))
        factor += coefficient * squared**i
    return vector * (32 * factor)
