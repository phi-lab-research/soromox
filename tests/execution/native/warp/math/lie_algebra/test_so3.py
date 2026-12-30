"""Direct device rotation tests."""

import numpy as np
import warp as wp

from soromox.execution.warp.math.expressions.lie_algebra import so3 as expression_so3
from soromox.execution.warp.math.lie_algebra import so3
from tests.execution.math_cases import TWISTS, transform

from .samples import samples


def test_rotation(device: str) -> None:
    """Check Rodrigues' formula, orthogonality and orientation.

    Args:
        device: Warp device alias.
    """
    rotations = samples(device)[0]
    for rotation, xi in zip(rotations, TWISTS, strict=True):
        np.testing.assert_allclose(rotation, transform(xi)[:3, :3], atol=2e-14, rtol=0)
        np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=2e-14, rtol=0)
        np.testing.assert_allclose(np.linalg.det(rotation), 1.0, atol=2e-14, rtol=0)


@wp.kernel
def _log_kernel(rotations: wp.array[wp.mat33d], vectors: wp.array[wp.vec3d]) -> None:
    """Compute the principal rotation vector for each input matrix.

    Args:
        rotations: Device rotation matrices.
        vectors: Rotation vectors in radians.

    Returns:
        None. Write the rotation vectors in place.
    """
    i = wp.tid()
    vectors[i] = so3.log(rotations[i])


def test_rotation_logarithm(device: str) -> None:
    """Recover rotations and flag the ambiguous axis at the half turn.

    Args:
        device: Warp device alias.
    """
    rotations = samples(device)[0].copy()
    rotations[-1] = np.diag([1.0, -1.0, -1.0])
    matrices = wp.array(rotations, dtype=wp.mat33d, device=device)
    vectors = wp.empty(len(rotations), dtype=wp.vec3d, device=device)
    wp.launch(
        _log_kernel, len(rotations), inputs=[matrices], outputs=[vectors], device=device
    )
    values = vectors.numpy()
    np.testing.assert_allclose(values[:-1], TWISTS[:-1, :3], atol=2e-14, rtol=0)
    recorded = np.asarray([expression_so3.log(r) for r in rotations[:-1]], float)
    np.testing.assert_allclose(recorded, values[:-1], atol=2e-14, rtol=0)
    assert np.isnan(values[-1]).all()
