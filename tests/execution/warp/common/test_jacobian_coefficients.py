# ruff: noqa: E402
"""Check Warp coefficients against independent Taylor expansions."""

import os

import numpy as np
import pytest

wp = pytest.importorskip("warp")

from soromox.execution.warp.common import (
    jacobian_coefficients as coefficients,
)
from soromox.execution.warp.common import se3
from tests.lie_algebra.test_jacobian_series import ANGLES, reference

DEVICE = "cuda:0" if os.environ.get("SOROMOX_TEST_CUDA") == "1" else "cpu"


@wp.kernel
def _evaluate(angles: wp.array[wp.float64], out: wp.array2d[wp.float64]):
    i = wp.tid()
    z = angles[i]
    x = z * z
    p = coefficients.planar_coefficients(z, wp.float64(0.0))
    dp = coefficients.planar_slopes(z, wp.float64(0.0))
    c = coefficients.spatial_left_jacobian_coefficients(x)
    dc = coefficients.spatial_left_jacobian_derivatives(x)
    f = se3._forward_coefficients(x)
    for k in range(3):
        out[i, k] = p[k]
        out[i, 14 + k] = f[k]
    out[i, 7] = wp.float64(0.5) * (p[2] - p[1])
    out[i, 8] = dp[0]
    out[i, 9] = dp[1]
    for k in range(4):
        out[i, 3 + k] = c[k]
        out[i, 10 + k] = dc[k]


def test_warp_jacobian_coefficients():
    angles = np.array([*ANGLES, *(-a for a in ANGLES)])
    out = wp.empty((angles.size, 17), dtype=wp.float64, device=DEVICE)
    wp.launch(
        _evaluate,
        dim=angles.size,
        inputs=[wp.array(angles, dtype=wp.float64, device=DEVICE), out],
        device=DEVICE,
    )
    values = out.numpy()
    for order in range(2):
        expected = np.stack([reference(float(t), order) for t in angles])
        np.testing.assert_allclose(
            values[:, order * 7 : order * 7 + 7], expected, rtol=3e-13
        )
    small = np.abs(angles) < 0.0496
    np.testing.assert_allclose(values[small, 14:], values[small, :3], rtol=1e-15)


@wp.kernel
def _actions(data: wp.array2d[se3.Vec6d], out: wp.array2d[se3.Vec6d]):
    """Apply the reduced tangent and its total derivative with both inputs moving."""
    i = wp.tid()
    xi = data[i, 0]
    rate = data[i, 1]
    v = data[i, 2]
    dv = data[i, 3]
    x = se3._angular_dot(xi, xi)
    dx = wp.float64(2.0) * se3._angular_dot(xi, rate)
    c = coefficients.spatial_left_jacobian_coefficients(x)
    dc = coefficients.spatial_left_jacobian_derivatives(x)
    out[i, 0] = se3._left_action(xi, v, c)
    out[i, 1] = se3._left_total_derivative_action(xi, rate, v, dv, c, dc * dx)


def test_reduced_actions_match_matrix_series():
    """Check arbitrary velocities and directions against the full adjoint series."""
    from tests.utils.test_motion_subspace import _matrix_series_reference

    rng = np.random.default_rng(307)
    data = rng.normal(size=(len(ANGLES), 4, 6))
    axes = data[:, 0, :3]
    axes *= (np.array(ANGLES) / np.linalg.norm(axes, axis=1))[:, None]
    out = wp.empty((len(data), 2), dtype=se3.Vec6d, device=DEVICE)
    wp.launch(
        _actions,
        dim=len(data),
        inputs=[wp.array(data, dtype=se3.Vec6d, device=DEVICE), out],
        device=DEVICE,
    )
    expected = []
    for xi, rate, v, dv in data:
        _, T, Td, *_ = _matrix_series_reference(
            1.0, np.eye(6), xi, np.zeros(6), rate, dv, v
        )
        expected.append((T @ v, Td @ v + T @ dv))
    np.testing.assert_allclose(out.numpy(), expected, rtol=1e-12, atol=1e-12)
