"""Independent matrix series for the native math tests. Requires only NumPy."""

import numpy as np

ANGLES = np.array([0.0, 1e-11, 1e-5, 0.049, 0.05, 0.8, 2.01, np.pi - 1e-10])
AXIS = np.array([1.0, -2.0, 2.0]) / 3
TWISTS = np.column_stack(
    (ANGLES[:, None] * AXIS, np.tile([0.4, -0.3, 0.2], (len(ANGLES), 1)))
)
DIRECTION = np.array([0.3, 0.2, -0.1, 0.4, 0.8, -0.2])


PLANAR_TWISTS = np.zeros_like(TWISTS)
PLANAR_TWISTS[:, 2] = np.where(np.arange(len(ANGLES)) % 2, -ANGLES, ANGLES)
PLANAR_TWISTS[:, 3:5] = TWISTS[:, 3:5]
PLANAR_DIRECTION = np.array([0.0, 0.0, -0.1, 0.4, 0.8, 0.0])
COORDINATE_ACCELERATION = np.array([0.0, 0.0, 0.6, -0.2, 0.5, 0.0])


def skew(x: np.ndarray) -> np.ndarray:
    """Construct a cross product matrix from its action on the basis vectors.

    Args:
        x: Three Cartesian components.

    Returns:
        Matrix mapping a vector y to x cross y.
    """
    return np.cross(x, np.eye(3)).T


def transform(xi: np.ndarray) -> np.ndarray:
    """Sum the homogeneous matrix exponential independently of Rodrigues' formula.

    Args:
        xi: Angular then linear twist, with rotational norm at most pi.

    Returns:
        Homogeneous transform including translation.
    """
    generator = np.zeros((4, 4))
    generator[:3, :3] = skew(xi[:3])
    generator[:3, 3] = xi[3:]
    term = np.eye(4)
    result = term.copy()
    for k in range(1, 40):
        term = term @ generator / k
        result += term
    return result


def left_jacobian_action_and_derivative(
    xi: np.ndarray, xi_dot: np.ndarray, value: np.ndarray, value_dot: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Differentiate the matrix series for J_l(xi) @ value.

    Args:
        xi: Angular then linear exponential coordinates.
        xi_dot: Directional derivative of xi.
        value: Vector acted on by the Jacobian.
        value_dot: Directional derivative of value.

    Returns:
        Left Jacobian action and its total directional derivative.
    """

    def ad(x: np.ndarray) -> np.ndarray:
        """Form the Lie bracket matrix.

        Args:
            x: Six exponential coordinates.

        Returns:
            Six by six matrix for the bracket with x.
        """
        w = skew(x[:3])
        return np.block([[w, np.zeros((3, 3))], [skew(x[3:]), w]])

    A, dA = ad(xi), ad(xi_dot)
    term = value.copy()
    rate = value_dot.copy()
    result, derivative = term.copy(), rate.copy()
    for k in range(1, 40):
        rate = (dA @ term + A @ rate) / (k + 1)
        term = A @ term / (k + 1)
        result += term
        derivative += rate
    return result, derivative


def check_planar_maps(
    rotations: np.ndarray, poses: np.ndarray, transforms: np.ndarray
) -> None:
    """Check native planar representations against an independent matrix exponential.

    Args:
        rotations: SO(2) matrices in sample order.
        poses: Headings and Cartesian translations.
        transforms: SE(2) matrices in sample order.
    """
    spatial = np.stack([transform(xi) for xi in PLANAR_TWISTS])
    planar = spatial[:, [0, 1, 3]][:, :, [0, 1, 3]]
    compact = np.column_stack((PLANAR_TWISTS[:, 2], planar[:, :2, 2]))
    np.testing.assert_allclose(rotations, planar[:, :2, :2], atol=2e-14, rtol=0)
    np.testing.assert_allclose(poses, compact, atol=2e-14, rtol=0)
    np.testing.assert_allclose(transforms, planar, atol=2e-14, rtol=0)
