"""Fourth order Magnus increments and their directions."""

import warp as wp

from ..math.lie_algebra.se3 import _ad_action
from ..math.spatial import Vec6d


@wp.struct
class Samples:
    length: wp.float64
    left: Vec6d
    right: Vec6d
    first: wp.float64
    second: wp.float64


@wp.func
def increment(samples: Samples) -> Vec6d:
    """Compose two strain samples on one physical interval.

    Args:
        samples: Ordered Gauss samples and physical length.

    Returns:
        Exponential coordinates of the interval.
    """
    h = samples.length
    return (samples.left + samples.right) * (h * wp.float64(0.5)) + _ad_action(
        samples.left, samples.right
    ) * (h * h * wp.float64(0.14433756729740643))


@wp.func
def direction(samples: Samples, left: Vec6d, right: Vec6d) -> Vec6d:
    """Differentiate the exponential coordinates before applying the left Jacobian.

    Args:
        samples: Primal samples.
        left: Direction at the first sample.
        right: Direction at the second sample.

    Returns:
        Direction of the Magnus increment.
    """
    h = samples.length
    return (left + right) * (h * wp.float64(0.5)) + (
        _ad_action(left, samples.right) + _ad_action(samples.left, right)
    ) * (h * h * wp.float64(0.14433756729740643))
