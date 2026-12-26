"""Direct device rotation tests."""

import numpy as np

from tests.execution.math_cases import TWISTS, transform

from .samples import samples


def test_rotation(device: str) -> None:
    """Check Rodrigues' formula, orthogonality and orientation.

    Args:
        device: Warp device alias.
    """
    rotations = samples(device)[0]
    for rotation, xi in zip(rotations, TWISTS, strict=True):
        np.testing.assert_allclose(rotation, transform(xi)[:3, :3], atol=2e-14, rtol=0)
        np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=2e-14, rtol=0)
        np.testing.assert_allclose(np.linalg.det(rotation), 1.0, atol=2e-14, rtol=0)
