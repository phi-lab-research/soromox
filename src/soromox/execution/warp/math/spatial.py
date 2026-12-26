"""Spatial vectors and padded matrices in angular then linear order."""

import warp as wp

Vec6d = wp.types.vector(length=6, dtype=wp.float64)
Mat6 = wp.types.matrix(shape=(6, 6), dtype=wp.float64)


@wp.func
def angular_part(spatial_vector: Vec6d) -> wp.vec3d:
    """Extract angular velocity.

    Args:
        spatial_vector: Spatial velocity in angular then linear order.

    Returns:
        Angular part of the input.
    """
    return wp.vec3d(spatial_vector[0], spatial_vector[1], spatial_vector[2])


@wp.func
def linear_part(spatial_vector: Vec6d) -> wp.vec3d:
    """Extract linear velocity.

    Args:
        spatial_vector: Spatial velocity in angular then linear order.

    Returns:
        Linear part of the input.
    """
    return wp.vec3d(spatial_vector[3], spatial_vector[4], spatial_vector[5])


@wp.func
def column(matrix: Mat6, column_index: int) -> Vec6d:
    """Read one spatial Jacobian column.

    Args:
        matrix: Padded Jacobian.
        column_index: Column index.

    Returns:
        Spatial screw at the selected index.
    """
    return Vec6d(
        matrix[0, column_index],
        matrix[1, column_index],
        matrix[2, column_index],
        matrix[3, column_index],
        matrix[4, column_index],
        matrix[5, column_index],
    )
