# ruff: noqa: UP018
"""Shared Warp operators for spatial rotations."""

from __future__ import annotations

import warp as wp

from .jacobian_coefficients import forward_coefficients

wp.set_module_options({"enable_backward": False})


@wp.func
def _rotation_entry(
    omega: wp.vec3d,
    angle_sq: wp.float64,
    exponential_coefficients: wp.vec3d,
    row: int,
    column: int,
) -> wp.float64:
    """Evaluate one entry of an SO(3) exponential rotation matrix.

    Args:
        omega: Rotational exponential coordinate.
        angle_sq: Squared norm of ``omega``.
        exponential_coefficients: Stable ``(sinc, cosc, tanc)`` coefficients.
        row: Matrix row index.
        column: Matrix column index.

    Returns:
        The selected rotation-matrix entry.
    """
    identity_entry = wp.float64(0.0)
    if row == column:
        identity_entry = wp.float64(1.0)
    skew_entry = wp.float64(0.0)
    if row == 0 and column == 1:
        skew_entry = -omega[2]
    elif row == 0 and column == 2:
        skew_entry = omega[1]
    elif row == 1 and column == 0:
        skew_entry = omega[2]
    elif row == 1 and column == 2:
        skew_entry = -omega[0]
    elif row == 2 and column == 0:
        skew_entry = -omega[1]
    elif row == 2 and column == 1:
        skew_entry = omega[0]
    skew_square_entry = omega[row] * omega[column] - angle_sq * identity_entry
    return (
        identity_entry
        + exponential_coefficients[0] * skew_entry
        + exponential_coefficients[1] * skew_square_entry
    )


@wp.func
def exp(omega: wp.vec3d) -> wp.mat33d:
    """Evaluate the SO(3) exponential directly using Rodrigues' formula.

    Args:
        omega: Rotation vector in radians.

    Returns:
        Rotation matrix with a stable limit at zero angle.
    """
    angle_sq = wp.dot(omega, omega)
    coefficients = forward_coefficients(angle_sq)
    result = wp.mat33d()
    for row in range(3):
        for col in range(3):
            result[row, col] = _rotation_entry(omega, angle_sq, coefficients, row, col)
    return result


@wp.func
def log(rotation: wp.mat33d) -> wp.vec3d:
    """Compute the principal rotation vector.

    Args:
        rotation: Rotation matrix.

    Returns:
        Rotation vector in radians, or NaNs at the half turn singularity.
    """
    vector = wp.float64(0.5) * wp.vec3d(
        rotation[2, 1] - rotation[1, 2],
        rotation[0, 2] - rotation[2, 0],
        rotation[1, 0] - rotation[0, 1],
    )
    sine = wp.length(vector)
    cosine = (wp.trace(rotation) - wp.float64(1.0)) * wp.float64(0.5)
    if sine > wp.float64(1.0e-10):
        return vector * (wp.atan2(sine, cosine) / sine)
    if cosine < wp.float64(0.0):
        return wp.vec3d(wp.float64(wp.nan))
    return vector


@wp.func
def from_planar_rotation(rotation: wp.mat22d) -> wp.mat33d:
    """Embed an xy rotation about the spatial z axis.

    Args:
        rotation: 2 by 2 planar rotation.

    Returns:
        3 by 3 rotation that preserves the z axis.
    """
    zero = wp.float64(0.0)
    return wp.mat33d(
        rotation[0, 0],
        rotation[0, 1],
        zero,
        rotation[1, 0],
        rotation[1, 1],
        zero,
        zero,
        zero,
        wp.float64(1.0),
    )
