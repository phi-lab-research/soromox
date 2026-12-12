# ruff: noqa: E402
"""Independent value and derivative checks for shared Warp complex arithmetic."""

import os

import numpy as np
import pytest

wp = pytest.importorskip("warp")

from soromox.execution.warp.common.complex import (
    complex_divide,
    complex_multiply,
    complex_power,
)


@wp.kernel
def _evaluate_complex(
    a: wp.array[wp.vec2d],
    b: wp.array[wp.vec2d],
    powers: wp.array[wp.int32],
    operation: int,
    result: wp.array[wp.vec2d],
):
    """Evaluate one complex operation for a batch of independent inputs.

    Args:
        a: First complex operands as real/imaginary pairs, shape (N,).
        b: Nonzero second operands as real/imaginary pairs, shape (N,).
        powers: Nonnegative integer powers, shape (N,).
        operation: Zero for multiplication, one for division, or two for powers.
        result: Caller-owned output of N complex pairs.

    Returns:
        None. Writes each operation result into its output element.
    """
    i = wp.tid()
    if operation == 0:
        result[i] = complex_multiply(a[i], b[i])
    elif operation == 1:
        result[i] = complex_divide(a[i], b[i])
    else:
        result[i] = complex_power(a[i], powers[i])


def _pairs(values):
    """Convert NumPy complex values into the Warp storage convention.

    Args:
        values: One-dimensional array of complex scalars.

    Returns:
        FP64 array of shape (N, 2) containing real and imaginary components.
    """
    return np.column_stack((values.real, values.imag))


@pytest.mark.parametrize("operation", [0, 1, 2])
def test_complex_values_and_adjoints(operation):
    """Compare Warp arithmetic and adjoints with complex analytic references.

    Args:
        operation: Zero for multiplication, one for division, or two for powers.

    Returns:
        None. Checks values and both operand adjoints, including zero bases,
        zero/first powers, and high degrees used by sectional harmonic modes.
    """
    device = "cuda:0" if os.environ.get("SOROMOX_TEST_CUDA") == "1" else "cpu"
    a = np.array([0j, 0j, 0.3 + 0.4j, -0.7 + 0.2j, 1j, 0.9 + 0.05j, 0.8 - 0.3j])
    b = np.array([1j, -2 + 1j, 0.5 - 0.3j, -1j, 2 + 3j, -0.7 - 0.8j, 0.4 + 0j])
    powers = np.array([0, 1, 2, 5, 127, 128, 3], dtype=np.int32)
    seed = np.array([1 + 2j, -1 + 3j, 0.4 - 0.7j, -2j, 3 + 1j, -0.5j, -2 + 4j])
    wa = wp.array(_pairs(a), dtype=wp.vec2d, device=device, requires_grad=True)
    wb = wp.array(_pairs(b), dtype=wp.vec2d, device=device, requires_grad=True)
    wn = wp.array(powers, dtype=wp.int32, device=device)
    result = wp.empty(len(a), dtype=wp.vec2d, device=device, requires_grad=True)
    with wp.Tape() as tape:
        wp.launch(
            _evaluate_complex,
            dim=len(a),
            inputs=[wa, wb, wn, operation],
            outputs=[result],
            device=device,
        )
    tape.backward(grads={result: wp.array(_pairs(seed), dtype=wp.vec2d, device=device)})

    if operation == 0:
        expected, da, db = a * b, b, a
    elif operation == 1:
        expected, da, db = a / b, 1 / b, -a / b**2
    else:
        expected = a**powers
        da = np.array(
            [0j if n == 0 else n * z ** (n - 1) for z, n in zip(a, powers, strict=True)]
        )
        db = np.zeros_like(b)
    # For a holomorphic map, real-vector adjoints equal seed * conjugate(df/dz).
    np.testing.assert_allclose(result.numpy(), _pairs(expected), rtol=2e-12, atol=2e-14)
    np.testing.assert_allclose(
        wa.grad.numpy(), _pairs(seed * np.conj(da)), rtol=2e-12, atol=2e-14
    )
    np.testing.assert_allclose(
        wb.grad.numpy(), _pairs(seed * np.conj(db)), rtol=2e-12, atol=2e-14
    )
