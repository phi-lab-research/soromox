# ruff: noqa: UP018
"""Planar rotations embedded in spatial axes."""

import warp as wp


@wp.func
def exp(angle: wp.float64) -> wp.mat33d:
    """Rotate about local z.

    Args:
        angle: Heading in radians.

    Returns:
        Embedded 3 by 3 rotation.
    """
    c = wp.cos(angle)
    s = wp.sin(angle)
    zero = wp.float64(0.0)
    return wp.mat33d(c, -s, zero, s, c, zero, zero, zero, wp.float64(1.0))
