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


@wp.func
def rotate(rotation: wp.vec2d, vector: wp.vec2d) -> wp.vec2d:
    """Rotate a vector using the cosine and sine of a planar angle.

    Args:
        rotation: Cosine and sine of the rotation.
        vector: Vector in local axes.

    Returns:
        Vector in parent axes.
    """
    return wp.vec2d(
        rotation[0] * vector[0] - rotation[1] * vector[1],
        rotation[1] * vector[0] + rotation[0] * vector[1],
    )
