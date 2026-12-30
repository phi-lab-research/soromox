"""Spatial vector operations and free base configuration updates."""

import numpy as np

from .elementary import sqrt
from .lie_algebra.so3 import rotation_coefficients


def skew_matrix(vector: np.ndarray) -> np.ndarray:
    """Build the matrix for a cross product with a numeric or symbolic vector.

    Args:
        vector: Three components in the local coordinate frame.

    Returns:
        Matrix whose product with ``v`` equals ``vector × v``.
    """
    x, y, z = vector
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], object)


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
