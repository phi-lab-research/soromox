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
