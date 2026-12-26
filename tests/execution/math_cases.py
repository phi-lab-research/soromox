"""Independent matrix series for the native math tests. Requires only NumPy."""

import numpy as np

ANGLES = np.array([0.0, 1e-11, 1e-5, 0.049, 0.05, 0.8, 2.01, np.pi - 1e-10])
AXIS = np.array([1.0, -2.0, 2.0]) / 3
TWISTS = np.column_stack(
    (ANGLES[:, None] * AXIS, np.tile([0.4, -0.3, 0.2], (len(ANGLES), 1)))
)
DIRECTION = np.array([0.3, 0.2, -0.1, 0.4, 0.8, -0.2])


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


def left_action(xi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Differentiate the series for the spatial left Jacobian along DIRECTION.

    Args:
        xi: Angular then linear exponential coordinate.

    Returns:
        Left Jacobian applied to DIRECTION and its derivative along DIRECTION.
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

    A, dA = ad(xi), ad(DIRECTION)
    term = DIRECTION.copy()
    rate = np.zeros(6)
    result, derivative = term.copy(), rate.copy()
    for k in range(1, 40):
        rate = (dA @ term + A @ rate) / (k + 1)
        term = A @ term / (k + 1)
        result += term
        derivative += rate
    return result, derivative
