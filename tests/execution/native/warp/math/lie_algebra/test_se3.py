"""Check the spatial exponential and its derivatives."""

import numpy as np

from soromox.execution.warp.math.expressions.lie_algebra import se3 as expression_se3
from tests.execution.math_cases import TWISTS

from .samples import check_exponential, samples


def test_spatial_exponential(device: str) -> None:
    """Check the SE(3) pose, action, total derivative and spatial acceleration.

    Args:
        device: Warp device alias.
    """
    check_exponential(device, is_planar=False)
    recorded = np.asarray([expression_se3.exp(xi) for xi in TWISTS], float)
    np.testing.assert_allclose(recorded, samples(device)[1], atol=2e-14, rtol=0)
