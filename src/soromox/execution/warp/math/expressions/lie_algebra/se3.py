"""Rigid transforms and left Jacobian products for Warp expression graphs."""

import numpy as np

from ..graph import ExpressionGraph
from ..spatial import cross, skew_matrix
from .so3 import rotation_coefficients


def exp(xi: np.ndarray) -> np.ndarray:
    """Evaluate a rigid transform from exponential coordinates.

    Args:
        xi: Rotation vector in radians followed by three translation
            coordinates in meters, expressed in the same frame.

    Returns:
        Homogeneous transform as a 4 by 4 array.
    """
    x, y, z = xi[:3]
    a, b, c = rotation_coefficients(x * x + y * y + z * z)
    skew = skew_matrix(xi[:3])
    square = skew @ skew
    pose = np.eye(4, dtype=object)
    pose[:3, :3] += skew * a + square * b
    pose[:3, 3] = (np.eye(3) + skew * b + square * c) @ xi[3:]
    return pose


def left_jacobian_columns(
    graph: ExpressionGraph, xi: np.ndarray, directions: np.ndarray
) -> np.ndarray:
    """Apply the SE(3) left Jacobian to every local increment direction.

    For the angular block use the two weights of the SO(3) left Jacobian.
    The linear block follows by varying the rotation vector along the
    translation. Its correction uses the same two weight derivatives for
    all columns, including at zero rotation.

    Args:
        graph: Owner of the increment expressions.
        xi: Angular and linear exponential coordinates.
        directions: Increment variations in columns, angular first.

    Returns:
        Spatial motion columns expressed about the parent origin.
    """
    omega, translation = xi[:3], xi[3:]
    angle_sq = graph.scalar(omega @ omega)
    _, b, c = rotation_coefficients(angle_sq)
    db, dc = graph.jvp(
        np.array([angle_sq], object),
        np.array([b, c], object),
        tangent=[2 * (omega @ translation)],
    )
    angular, linear = directions[:3], directions[3:]
    first = cross(omega, angular)
    second = cross(omega, first)
    lower = cross(translation, angular) + cross(omega, linear)
    lower_second = cross(translation, first) + cross(omega, lower)
    return np.vstack(
        (
            angular + first * b + second * c,
            linear + lower * b + lower_second * c + first * db + second * dc,
        )
    )
