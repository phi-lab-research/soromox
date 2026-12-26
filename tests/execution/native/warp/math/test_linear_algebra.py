"""Small system solves on Warp."""

import numpy as np
import warp as wp

from soromox.execution.warp.math.linear_algebra import cholesky_solve
from soromox.execution.warp.math.spatial import Mat6, Vec6d


@wp.kernel
def _solve(matrix: Mat6, rhs: Vec6d, out: wp.array[Vec6d]) -> None:
    """Solve leading principal systems of different sizes.

    Args:
        matrix: Positive definite coefficient matrix.
        rhs: Right hand side.
        out: Solutions followed by a singular case.

    Returns:
        None. Write one solution per active dimension.
    """
    i = wp.tid()
    if i < 6:
        out[i] = cholesky_solve(matrix, rhs, i + 1)
    else:
        out[i] = cholesky_solve(Mat6(), rhs, 2)


def test_cholesky_solve(device: str) -> None:
    """Check active blocks, padding and a singular pivot.

    Args:
        device: Warp device alias.
    """
    matrix = np.eye(6) * 2 + np.ones((6, 6))
    rhs = np.arange(6, dtype=np.float64)
    out = wp.empty(7, dtype=Vec6d, device=device)
    wp.launch(
        _solve,
        dim=7,
        inputs=[Mat6(*matrix.ravel()), Vec6d(*rhs)],
        outputs=[out],
        device=device,
    )
    result = out.numpy()
    for n in range(1, 7):
        x = result[n - 1]
        np.testing.assert_allclose(matrix[:n, :n] @ x[:n], rhs[:n], atol=2e-14)
        np.testing.assert_array_equal(x[n:], 0)
    assert np.isnan(result[6, 0])
