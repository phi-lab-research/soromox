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


@wp.func
def planar_components(value: Vec6d) -> wp.vec3d:
    """Restrict a spatial vector to the declared xy plane.

    Args:
        value: Angular and linear motion.

    Returns:
        Angular z followed by linear x and y.
    """
    return wp.vec3d(value[2], value[3], value[4])


@wp.func
def spatial_components(value: wp.vec3d) -> Vec6d:
    """Embed a planar velocity or acceleration in spatial axes.

    Args:
        value: Angular z followed by linear x and y.

    Returns:
        Six motion components with zero out-of-plane entries.
    """
    out = Vec6d()
    out[2] = value[0]
    out[3] = value[1]
    out[4] = value[2]
    return out
