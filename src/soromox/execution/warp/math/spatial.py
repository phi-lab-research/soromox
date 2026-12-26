"""Spatial vectors and padded matrices in angular then linear order."""

import warp as wp

Vec6d = wp.types.vector(length=6, dtype=wp.float64)
Mat6 = wp.types.matrix(shape=(6, 6), dtype=wp.float64)


@wp.func
def angular_part(x: Vec6d) -> wp.vec3d:
    """Extract angular velocity.

    Args:
        x: Spatial velocity in angular then linear order.

    Returns:
        Angular part of the input.
    """
    return wp.vec3d(x[0], x[1], x[2])


@wp.func
def linear_part(x: Vec6d) -> wp.vec3d:
    """Extract linear velocity.

    Args:
        x: Spatial velocity in angular then linear order.

    Returns:
        Linear part of the input.
    """
    return wp.vec3d(x[3], x[4], x[5])


@wp.func
def column(A: Mat6, j: int) -> Vec6d:
    """Read one spatial Jacobian column.

    Args:
        A: Padded Jacobian.
        j: Column index.

    Returns:
        Spatial screw at the selected index.
    """
    return Vec6d(A[0, j], A[1, j], A[2, j], A[3, j], A[4, j], A[5, j])
