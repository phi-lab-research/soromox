"""Device transforms and analytical velocity derivatives."""

import numpy as np

from tests.execution.math_cases import TWISTS, left_action, transform

from .samples import samples


def test_spatial_exponential(device: str) -> None:
    """Compare poses and both left Jacobian actions against independent series.

    Args:
        device: Warp device alias.
    """
    _, poses, velocities, derivatives = samples(device)
    np.testing.assert_allclose(
        poses, [transform(x) for x in TWISTS], atol=2e-14, rtol=0
    )
    expected = np.array([left_action(x) for x in TWISTS])
    np.testing.assert_allclose(velocities, expected[:, 0], atol=1e-13, rtol=0)
    np.testing.assert_allclose(derivatives, expected[:, 1], atol=1e-13, rtol=0)
