# ruff: noqa: E402
"""Values and native adjoints for fixed polynomial and linear maps."""

import os

import numpy as np
import pytest

wp = pytest.importorskip("warp")
from soromox.execution.warp.common.fixed_coefficients import (
    chebyshev_function,
    linear_function,
)

COEFFICIENTS = np.array([[0.5, -0.3], [0.2, 0.6], [-0.7, 0.4], [0.8, 0.2], [0.3, -0.1]])
MATRIX = np.array([[0.3, 0.2], [-0.5, 0.7], [0.9, -0.4]])
polynomial = chebyshev_function(COEFFICIENTS)
linear = linear_function(MATRIX)
second_linear = linear_function(-2 * MATRIX)


@wp.kernel
def _evaluate(
    z: wp.array(dtype=wp.float64),
    x: wp.array(dtype=wp.vec3d),
    out: wp.array(dtype=wp.float64),
):
    """Evaluate a weighted scalar objective for both fixed maps.

    Args:
        z: Scalar polynomial coordinates.
        x: Linear-map input vectors.
        out: Scalar objective output for each sample.

    Returns:
        None. Writes the objective into out.
    """
    i = wp.tid()
    p = polynomial(z[i])
    a, b = linear(x[i]), second_linear(x[i])
    out[i] = p[0] + wp.float64(2.0) * p[1] + a[0] + a[1] + b[0]


def test_fixed_maps_and_adjoints():
    """Compare values and reverse derivatives with independent NumPy formulas.

    Returns:
        None. Both native maps and all input derivatives must agree.
    """
    device = "cuda:0" if os.environ.get("SOROMOX_TEST_CUDA") == "1" else "cpu"
    coordinates = np.array([-1.0, -0.4, 0.0, 0.3, 1.0])
    inputs = np.arange(15, dtype=float).reshape(5, 3) / 7
    z = wp.array(coordinates, dtype=wp.float64, device=device, requires_grad=True)
    x = wp.array(inputs, dtype=wp.vec3d, device=device, requires_grad=True)
    out = wp.empty(5, dtype=wp.float64, device=device, requires_grad=True)
    with wp.Tape() as tape:
        wp.launch(_evaluate, dim=5, inputs=[z, x, out], device=device)
    tape.backward(grads={out: wp.ones(5, dtype=wp.float64, device=device)})
    weights = np.array([1.0, 2.0])
    expected = np.polynomial.chebyshev.chebval(
        coordinates, COEFFICIENTS
    ).T @ weights + inputs @ (MATRIX[:, 1] - MATRIX[:, 0])
    dz = (
        np.polynomial.chebyshev.chebval(
            coordinates, np.polynomial.chebyshev.chebder(COEFFICIENTS)
        ).T
        @ weights
    )
    np.testing.assert_allclose(out.numpy(), expected, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(z.grad.numpy(), dz, rtol=1e-13, atol=1e-14)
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
        None. Both factories must reject the data.
    """
    for factory in [chebyshev_function, linear_function]:
        with pytest.raises(ValueError, match="finite, nonempty matrix"):
            factory(coefficients)
