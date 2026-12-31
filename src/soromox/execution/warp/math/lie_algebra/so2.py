# ruff: noqa: UP018
"""Rotations in the xy plane."""

import warp as wp


@wp.func
def exp(angle: wp.float64) -> wp.mat22d:
    """Map a heading to a planar rotation.

    Args:
        angle: Heading in radians.

    Returns:
        2 by 2 rotation.
    """
    c = wp.cos(angle)
    s = wp.sin(angle)
    return wp.mat22d(c, -s, s, c)
