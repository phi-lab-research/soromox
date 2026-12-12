# ruff: noqa: E402
"""Values and native adjoints for fixed spline and linear maps."""

import os

import numpy as np
import pytest

wp = pytest.importorskip("warp")
from soromox.execution.warp.common.fixed_coefficients import (
    cubic_spline_function,
    linear_function,
)

MATRIX = np.array([[0.3, 0.2], [-0.5, 0.7], [0.9, -0.4]])
linear = linear_function(MATRIX)
second_linear = linear_function(-2 * MATRIX)


@wp.kernel
def _evaluate(
    x: wp.array(dtype=wp.vec3d),
    out: wp.array(dtype=wp.float64),
):
    """Evaluate a weighted scalar objective for both fixed maps.

    Args:
        x: Linear-map input vectors.
        out: Scalar objective output for each sample.

    Returns:
        None. Writes the objective into out.
    """
    i = wp.tid()
    a, b = linear(x[i]), second_linear(x[i])
    out[i] = a[0] + a[1] + b[0]


def test_fixed_maps_and_adjoints():
    """Compare values and reverse derivatives with independent NumPy formulas.

    Returns:
        None. Both native maps and all input derivatives must agree.
    """
    device = "cuda:0" if os.environ.get("SOROMOX_TEST_CUDA") == "1" else "cpu"
    inputs = np.arange(15, dtype=float).reshape(5, 3) / 7
    x = wp.array(inputs, dtype=wp.vec3d, device=device, requires_grad=True)
    out = wp.empty(5, dtype=wp.float64, device=device, requires_grad=True)
    with wp.Tape() as tape:
        wp.launch(_evaluate, dim=5, inputs=[x, out], device=device)
    tape.backward(grads={out: wp.ones(5, dtype=wp.float64, device=device)})
    expected = inputs @ (MATRIX[:, 1] - MATRIX[:, 0])
    np.testing.assert_allclose(out.numpy(), expected, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(
        x.grad.numpy(),
        np.broadcast_to(MATRIX[:, 1] - MATRIX[:, 0], (5, 3)),
        rtol=1e-13,
        atol=1e-14,
    )


@pytest.mark.parametrize(
    "coefficients", [[], [1.0], np.empty((0, 2)), [[np.nan]], [[np.inf]]]
)
def test_fixed_maps_reject_invalid_coefficients(coefficients):
    """Reject invalid tables before generating native literals.

    Args:
        coefficients: Malformed, empty, or nonfinite coefficient data.

    Returns:
        None. The linear map must reject the data.
    """
    with pytest.raises(ValueError, match="finite, nonempty matrix"):
        linear_function(coefficients)


def test_cubic_spline_values_and_adjoints():
    """Check the native local spline against a known cubic and its gradient."""
    from scipy.interpolate import make_interp_spline

    grid = np.linspace(-1.0, 1.0, 7)
    x, y, z = np.meshgrid(grid, grid, grid, indexing="ij")
    coefficients = (x**3 + x * y + y * z**2)[..., None]
    for axis in range(3):
        fit = make_interp_spline(grid, coefficients, axis=axis)
        coefficients = np.moveaxis(fit.c, 0, axis)
    spline = cubic_spline_function(coefficients, fit.t)

    @wp.kernel
    def evaluate(x: wp.array(dtype=wp.vec3d), out: wp.array(dtype=wp.float64)):
        """Evaluate the scalar cubic at each input coordinate.

        Args:
            x: Three-dimensional input points.
            out: Scalar objective for each point.

        Returns:
            None. Writes the values to out.
        """
        i = wp.tid()
        out[i] = spline(x[i])[0]

    device = "cuda:0" if os.environ.get("SOROMOX_TEST_CUDA") == "1" else "cpu"
    # Include both domain ends, every knot, and points on either side of knots.
    coordinate = np.r_[grid, grid[1:-1] - 1e-8, grid[1:-1] + 1e-8, [-0.83, 0.17, 0.86]]
    points = np.stack([coordinate, coordinate[::-1], coordinate * 0.7], axis=1)
    inputs = wp.array(points, dtype=wp.vec3d, device=device, requires_grad=True)
    out = wp.empty(len(points), dtype=wp.float64, device=device, requires_grad=True)
    with wp.Tape() as tape:
        wp.launch(evaluate, dim=len(points), inputs=[inputs, out], device=device)
    tape.backward(grads={out: wp.ones(len(points), dtype=wp.float64, device=device)})
    x, y, z = points.T
    np.testing.assert_allclose(
        out.numpy(), x**3 + x * y + y * z**2, rtol=2e-12, atol=2e-12
    )
    np.testing.assert_allclose(
        inputs.grad.numpy(),
        np.stack([3 * x * x + y, x + z * z, 2 * y * z], axis=1),
        rtol=2e-12,
        atol=2e-12,
    )
