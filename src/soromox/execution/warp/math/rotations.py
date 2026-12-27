"""Rotate frame Jacobians on Warp devices."""

from typing import Any

import warp as wp


@wp.kernel
def _rotate_jacobian_to_local_kernel(
    poses: wp.array3d[Any], jacobians: wp.array3d[Any]
) -> None:
    """Rotate one three component column in place.

    Args:
        poses: Frame transforms.
        jacobians: World Jacobians.

    Returns:
        None. Write local Jacobians.
    """
    i, b, j = wp.tid()
    v = wp.vec3d()
    for k in range(3):
        for r in range(3):
            v[k] += wp.float64(poses[i, r, k]) * wp.float64(jacobians[i, 3 * b + r, j])
    for k in range(3):
        jacobians[i, 3 * b + k, j] = type(jacobians[i, 0, j])(v[k])


def rotate_jacobian_to_local(poses: wp.array, jacobians: wp.array) -> wp.array:
    """Rotate both blocks of point velocity into local axes.

    Args:
        poses: Frame transforms.
        jacobians: World Jacobians.

    Returns:
        Local Jacobians in the provided storage.
    """
    num_frames = poses.size // 16
    num_dofs = jacobians.shape[-1]
    if num_dofs:
        wp.launch(
            _rotate_jacobian_to_local_kernel,
            (num_frames, 2, num_dofs),
            inputs=[
                poses.reshape((num_frames, 4, 4)),
                jacobians.reshape((num_frames, 6, num_dofs)),
            ],
            device=poses.device,
        )
    return jacobians
