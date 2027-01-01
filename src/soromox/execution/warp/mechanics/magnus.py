"""Fourth order Magnus increments and their directions."""

from typing import Any

import warp as wp

from ..math.lie_algebra import se2, se3
from ..math.spatial import Vec6d


@wp.struct
class Samples:
    length: wp.float64
    left: Vec6d
    right: Vec6d
    first: wp.float64
    second: wp.float64


@wp.func
def _bracket(left: Any, right: Any) -> Any:
    """Select the Lie bracket at kernel compilation.

    Args:
        left: Planar or spatial twist.
        right: Twist of the same type.

    Returns:
        Commutator in the input algebra.
    """
    if wp.static(len(left) == 3):
        return se2.bracket(left, right)
    else:
        return se3.bracket(left, right)


@wp.func
def increment(length: wp.float64, left: Any, right: Any) -> Any:
    """Compose two Gauss strains with the fourth order Magnus rule.

    Args:
        length: Physical interval length in meters.
        left: First planar or spatial strain.
        right: Second strain of the same type.

    Returns:
        Exponential coordinates in the input algebra.
    """
    return (left + right) * (length * wp.float64(0.5)) + _bracket(left, right) * (
        length * length * wp.float64(0.14433756729740643)
    )


@wp.func
def increment_direction(
    length: wp.float64, left: Any, right: Any, left_rate: Any, right_rate: Any
) -> Any:
    """Apply the product rule for one motion column.

    Args:
        length: Physical interval length in meters.
        left: First planar or spatial strain.
        right: Second strain.
        left_rate: Direction at the first sample.
        right_rate: Direction at the second sample.

    Returns:
        First directional derivative of the increment.
    """
    return (left_rate + right_rate) * (length * wp.float64(0.5)) + (
        _bracket(left_rate, right) + _bracket(left, right_rate)
    ) * (length * length * wp.float64(0.14433756729740643))


@wp.func
def increment_rates(
    length: wp.float64, left: Any, right: Any, left_rate: Any, right_rate: Any
) -> tuple[Any, Any]:
    """Evaluate both time derivatives at constant generalized velocity.

    Args:
        length: Physical interval length in meters.
        left: First planar or spatial strain.
        right: Second strain.
        left_rate: Strain rate at the first sample.
        right_rate: Strain rate at the second sample.

    Returns:
        Increment rate and its quadratic acceleration term.
    """
    return increment_direction(length, left, right, left_rate, right_rate), _bracket(
        left_rate, right_rate
    ) * (length * length * wp.float64(0.28867513459481287))
