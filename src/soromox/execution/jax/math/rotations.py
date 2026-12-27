"""Hamilton quaternion operations and Jacobian rotations."""

import jax.numpy as jnp
from jax import Array

from .lie_algebra.so3 import skew


def normalize_quaternion(quaternions: Array) -> Array:
    """Normalize orientations.

    Args:
        quaternions: Rows of xyzw components.

    Returns:
        Unit quaternion rows.
    """
    return quaternions / jnp.linalg.norm(quaternions, axis=1, keepdims=True)


def quaternion_product(left: Array, right: Array) -> Array:
    """Compute the Hamilton product.

    Args:
        left: Left factors.
        right: Right factors.

    Returns:
        Product rows.
    """
    u, v = left[:, :3], right[:, :3]
    return jnp.concatenate(
        (
            left[:, 3:] * v + right[:, 3:] * u + jnp.cross(u, v),
            left[:, 3:] * right[:, 3:] - jnp.sum(u * v, axis=1, keepdims=True),
        ),
        axis=1,
    )


def quaternion_to_rotation_matrix(quaternion: Array) -> Array:
    """Convert xyzw orientation into an orthogonal matrix.

    Args:
        quaternion: One nonzero quaternion.

    Returns:
        Rotation from local to world axes.
    """
    unit = quaternion / jnp.linalg.norm(quaternion)
    cross = skew(unit[:3])
    return jnp.eye(3, dtype=unit.dtype) + 2 * (unit[3] * cross + cross @ cross)


def rotate_jacobian_to_local(poses: Array, jacobians: Array) -> Array:
    """Rotate both blocks of point velocity into local axes.

    Args:
        poses: Frame transforms.
        jacobians: World Jacobians.

    Returns:
        Local Jacobians.
    """
    rotate = jnp.swapaxes(poses[..., :3, :3], -1, -2)
    return jnp.concatenate(
        (rotate @ jacobians[..., :3, :], rotate @ jacobians[..., 3:, :]), axis=-2
    )
