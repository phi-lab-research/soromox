"""Run the Warp primitives on the shared set of exponential coordinates."""

import numpy as np
import warp as wp

from soromox.execution.warp.math.lie_algebra import se3, so3
from soromox.execution.warp.math.lie_algebra.jacobian_coefficients import (
    spatial_left_jacobian_coefficients,
    spatial_left_jacobian_derivatives,
)
from soromox.execution.warp.math.spatial import Vec6d, angular_part
from tests.execution.math_cases import DIRECTION, TWISTS


@wp.kernel
def _maps(
    x: wp.array[Vec6d],
    dx: Vec6d,
    rotations: wp.array[wp.mat33d],
    transforms: wp.array[wp.mat44d],
    motion: wp.array[Vec6d],
    rate: wp.array[Vec6d],
) -> None:
    """Evaluate the spatial exponential and derivative actions on the device.

    Args:
        x: Spatial twists.
        dx: Common perturbation.
        rotations: Direct SO(3) outputs.
        transforms: Homogeneous transformations.
        motion: Left Jacobian applied to the perturbation.
        rate: Derivative of that action along the perturbation.

    Returns:
        None. Each thread writes one sample.
    """
    i = wp.tid()
    xi = x[i]
    omega = angular_part(xi)
    rotations[i] = so3.exp(omega)
    transforms[i] = se3.exp(xi)
    a = wp.dot(omega, omega)
    c = spatial_left_jacobian_coefficients(a)
    dc = spatial_left_jacobian_derivatives(a) * (
        wp.float64(2.0) * wp.dot(omega, angular_part(dx))
    )
    motion[i] = se3.left_jacobian_action(xi, dx, c)
    rate[i] = se3.left_jacobian_derivative_action(xi, dx, dx, Vec6d(), c, dc)


def samples(device: str) -> tuple[np.ndarray, ...]:
    """Evaluate the maps at small and finite rotations.

    Args:
        device: Warp device alias.

    Returns:
        Host copies of rotations, transforms, motion and its derivative.
    """
    x = wp.array(TWISTS, dtype=Vec6d, device=device)
    out = [
        wp.empty(len(TWISTS), dtype=dtype, device=device)
        for dtype in (wp.mat33d, wp.mat44d, Vec6d, Vec6d)
    ]
    wp.launch(
        _maps,
        dim=len(TWISTS),
        inputs=[x, Vec6d(*DIRECTION)],
        outputs=out,
        device=device,
    )
    return tuple(value.numpy() for value in out)
