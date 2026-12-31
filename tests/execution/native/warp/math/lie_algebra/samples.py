"""Run the Warp primitives on the shared set of exponential coordinates."""

import numpy as np
import warp as wp

from soromox.execution.warp.math.lie_algebra import se2, se3, so3
from soromox.execution.warp.math.lie_algebra.jacobian_coefficients import (
    planar_left_jacobian_coefficients,
    planar_left_jacobian_derivatives,
    spatial_left_jacobian_coefficients,
    spatial_left_jacobian_derivatives,
)
from soromox.execution.warp.math.spatial import (
    Vec6d,
    angular_part,
    planar_components,
    spatial_components,
)
from tests.execution.math_cases import (
    COORDINATE_ACCELERATION,
    DIRECTION,
    PLANAR_DIRECTION,
    PLANAR_TWISTS,
    TWISTS,
    left_jacobian_action_and_derivative,
    transform,
)


@wp.kernel
def _evaluate_maps_kernel(
    coordinates: wp.array[Vec6d],
    xi_dot: Vec6d,
    xi_ddot: Vec6d,
    value: Vec6d,
    value_dot: Vec6d,
    is_planar: bool,
    rotations: wp.array[wp.mat33d],
    transforms: wp.array[wp.mat44d],
    actions: wp.array[Vec6d],
    action_rates: wp.array[Vec6d],
    accelerations: wp.array[Vec6d],
) -> None:
    """Evaluate one exponential and its Jacobian products per thread.

    Args:
        coordinates: Angular first exponential coordinates.
        xi_dot: Coordinate velocity.
        xi_ddot: Coordinate acceleration.
        value: Input to the left Jacobian.
        value_dot: Rate of the input vector.
        is_planar: Use the embedded SE(2) operations.
        rotations: Direct SO(3) outputs.
        transforms: Homogeneous transformations.
        actions: Left Jacobian applied to value.
        action_rates: Total derivative of the action.
        accelerations: Time derivative of the spatial twist.

    Returns:
        None. Each thread fills its own output row.
    """
    i = wp.tid()
    xi = coordinates[i]
    omega = angular_part(xi)
    rotations[i] = so3.exp(omega)
    angle_squared_rate = wp.float64(2.0) * wp.dot(omega, angular_part(xi_dot))
    if is_planar:
        planar_xi = planar_components(xi)
        planar_rate = planar_components(xi_dot)
        planar_value = planar_components(value)
        transforms[i] = se3.from_planar_pose(se2.exp_pose(planar_xi))
        planar_coefficients = planar_left_jacobian_coefficients(xi[2], wp.float64(2.0))
        planar_rates = (
            planar_left_jacobian_derivatives(xi[2], planar_coefficients)
            * angle_squared_rate
        )
        actions[i] = spatial_components(
            se2.left_jacobian_action(planar_xi, planar_value, planar_coefficients)
        )
        action_rates[i] = spatial_components(
            se2.left_jacobian_action_derivative(
                planar_xi,
                planar_rate,
                planar_value,
                planar_components(value_dot),
                planar_coefficients,
                planar_rates,
            )
        )
        accelerations[i] = spatial_components(
            se2.spatial_acceleration(
                planar_xi, planar_rate, planar_components(xi_ddot), planar_coefficients
            )
        )
    else:
        transforms[i] = se3.exp(xi)
        angle_squared = wp.dot(omega, omega)
        spatial_coefficients = spatial_left_jacobian_coefficients(angle_squared)
        spatial_rates = (
            spatial_left_jacobian_derivatives(angle_squared) * angle_squared_rate
        )
        actions[i] = se3.left_jacobian_action(xi, value, spatial_coefficients)
        action_rates[i] = se3.left_jacobian_action_derivative(
            xi, xi_dot, value, value_dot, spatial_coefficients, spatial_rates
        )
        accelerations[i] = se3.spatial_acceleration(
            xi, xi_dot, xi_ddot, spatial_coefficients
        )


def samples(
    device: str,
    *,
    is_planar: bool = False,
    value: np.ndarray | None = None,
    value_dot: np.ndarray | None = None,
) -> tuple[np.ndarray, ...]:
    """Evaluate the maps at small and finite rotations.

    Args:
        device: Warp device alias.
        is_planar: Use the planar sample set and formulas.
        value: Input to the left Jacobian. Defaults to the coordinate velocity.
        value_dot: Directional derivative of the input. Defaults to zero.

    Returns:
        Host copies of rotations, transforms, actions, rates and accelerations.
    """
    coordinates = PLANAR_TWISTS if is_planar else TWISTS
    xi_dot = PLANAR_DIRECTION if is_planar else DIRECTION
    value = xi_dot if value is None else value
    value_dot = np.zeros(6) if value_dot is None else value_dot
    out = [
        wp.empty(len(coordinates), dtype=dtype, device=device)
        for dtype in (wp.mat33d, wp.mat44d, Vec6d, Vec6d, Vec6d)
    ]
    wp.launch(
        _evaluate_maps_kernel,
        dim=len(coordinates),
        inputs=[
            wp.array(coordinates, dtype=Vec6d, device=device),
            Vec6d(*xi_dot),
            Vec6d(*COORDINATE_ACCELERATION),
            Vec6d(*value),
            Vec6d(*value_dot),
            is_planar,
        ],
        outputs=out,
        device=device,
    )
    return tuple(value.numpy() for value in out)


def check_exponential(device: str, *, is_planar: bool) -> None:
    """Compare both action derivatives and acceleration against matrix series.

    Args:
        device: Warp device alias.
        is_planar: Check embedded planar motion when true.
    """
    coordinates = PLANAR_TWISTS if is_planar else TWISTS
    xi_dot = PLANAR_DIRECTION if is_planar else DIRECTION
    for value, value_dot in ((xi_dot, np.zeros(6)), (COORDINATE_ACCELERATION, xi_dot)):
        _, poses, actions, rates, accelerations = samples(
            device, is_planar=is_planar, value=value, value_dot=value_dot
        )
        expected = np.array(
            [
                left_jacobian_action_and_derivative(x, xi_dot, value, value_dot)
                for x in coordinates
            ]
        )
        expected_acceleration = [
            left_jacobian_action_and_derivative(
                x, xi_dot, xi_dot, COORDINATE_ACCELERATION
            )[1]
            for x in coordinates
        ]
        np.testing.assert_allclose(
            poses, [transform(x) for x in coordinates], atol=2e-14, rtol=0
        )
        np.testing.assert_allclose(actions, expected[:, 0], atol=1e-13, rtol=0)
        np.testing.assert_allclose(rates, expected[:, 1], atol=1e-13, rtol=0)
        np.testing.assert_allclose(
            accelerations, expected_acceleration, atol=1e-13, rtol=0
        )
