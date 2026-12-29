"""Spatial operations for numeric arrays and scalar expressions."""

from math import factorial

import numpy as np

from .elementary import cos, positive, sin, sqrt, step
from .graph import ExpressionGraph, Scalar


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


def skew_matrix(vector: np.ndarray) -> np.ndarray:
    """Build the matrix for a cross product with a numeric or symbolic vector.

    Args:
        vector: Three components in the local coordinate frame.

    Returns:
        Matrix whose product with ``v`` equals ``vector × v``.
    """
    x, y, z = vector
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], object)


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
    skew = skew_matrix(xi[:3])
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


def configuration_rate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Map generalized velocity into a configuration derivative.

    Args:
        q: Configuration, optionally starting with a free base quaternion.
        v: Generalized velocities with angular velocity first for a free base.

    Returns:
        Configuration rate in storage coordinates.
    """
    if len(q) == len(v):
        return v
    return np.r_[
        0.5 * (v[:3] * q[3] + cross(v[:3], q[:3])), -0.5 * (v[:3] @ q[:3]), v[3:]
    ]


def normalize_configuration(q: np.ndarray) -> np.ndarray:
    """Normalize the leading quaternion.

    Args:
        q: Free base configuration.

    Returns:
        Configuration with unit quaternion and original remaining entries.
    """
    return np.r_[q[:4] / sqrt(q[:4] @ q[:4]), q[4:]]


def retract_configuration(q: np.ndarray, v: np.ndarray, dt: float) -> np.ndarray:
    """Advance a configuration using a velocity increment.

    Args:
        q: Initial configuration.
        v: Generalized velocities.
        dt: Step duration in seconds.

    Returns:
        Updated configuration with normalized free base orientation.
    """
    if len(q) == len(v):
        return q + v * dt
    half = v[:3] * (dt / 2)
    a, b, _ = rotation_coefficients(half @ half)
    return normalize_configuration(
        np.r_[
            q[:4] * (1.0 - (half @ half) * b) + configuration_rate(q, v)[:4] * (a * dt),
            q[4:] + v[3:] * dt,
        ]
    )


def log_so3(rotation: np.ndarray) -> np.ndarray:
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
