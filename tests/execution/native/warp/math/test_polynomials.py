"""Fixed polynomial evaluation on the device."""

import numpy as np
import warp as wp

from soromox.execution.warp.math.polynomials import polynomial_function

quadratic = polynomial_function((2.0, -3.0, 0.5))


@wp.kernel
def _evaluate(x: wp.array[wp.float64], out: wp.array[wp.float64]) -> None:
    """Apply the fixed polynomial to a vector.

    Args:
        x: Input samples.
        out: Polynomial values.

    Returns:
        None. Write one result per thread.
    """
    i = wp.tid()
    out[i] = quadratic(x[i])


def test_horner(device: str) -> None:
    """Check ascending coefficients for negative, zero and positive inputs.

    Args:
        device: Warp device alias.
    """
    x = np.array([-1.5, 0.0, 2.0])
    out = wp.empty(len(x), dtype=wp.float64, device=device)
    wp.launch(
        _evaluate,
        dim=len(x),
        inputs=[wp.array(x, device=device)],
        outputs=[out],
        device=device,
    )
    np.testing.assert_allclose(out.numpy(), 2 - 3 * x + 0.5 * x**2)
