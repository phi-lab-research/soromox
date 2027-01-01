"""Check the planar exponential and its derivatives."""

import numpy as np
import warp as wp

from soromox.execution.warp.math.lie_algebra import se2, so2
from tests.execution.math_cases import PLANAR_TWISTS, check_planar_maps

from .samples import check_exponential


def test_planar_exponential(device: str) -> None:
    """Check the SE(2) pose, action, total derivative and spatial acceleration.

    Args:
        device: Warp device alias.
    """
    check_exponential(device, is_planar=True)


@wp.kernel
def _planar_maps_kernel(
    twists: wp.array[wp.vec3d],
    rotations: wp.array[wp.mat22d],
    poses: wp.array[wp.vec3d],
    transforms: wp.array[wp.mat33d],
    rotated: wp.array[wp.vec2d],
) -> None:
    """Evaluate the native representations before spatial embedding.

    Args:
        twists: Planar exponential coordinates.
        rotations: Output rotation matrices.
        poses: Output headings and translations.
        transforms: Output homogeneous transforms.
        rotated: Linear components rotated by the twist angle.
    """
    i = wp.tid()
    xi = twists[i]
    rotations[i] = so2.exp(xi[0])
    poses[i] = se2.exp_pose(xi)
    transforms[i] = se2.exp(xi)
    rotation = wp.vec2d(wp.cos(xi[0]), wp.sin(xi[0]))
    rotated[i] = so2.rotate(rotation, wp.vec2d(xi[1], xi[2]))


def test_planar_maps(device: str) -> None:
    """Verify the matrix shapes and compact translation on the selected device.

    Args:
        device: Warp device alias.
    """
    twists = wp.array(PLANAR_TWISTS[:, 2:5].copy(), dtype=wp.vec3d, device=device)
    outputs = [
        wp.empty(len(twists), dtype=dtype, device=device)
        for dtype in (wp.mat22d, wp.vec3d, wp.mat33d)
    ]
    rotated = wp.empty(len(twists), dtype=wp.vec2d, device=device)
    wp.launch(
        _planar_maps_kernel,
        dim=len(twists),
        inputs=[twists],
        outputs=[*outputs, rotated],
        device=device,
    )
    rotations, poses, transforms = (out.numpy() for out in outputs)
    check_planar_maps(rotations, poses, transforms)
    expected = np.einsum("nij,nj->ni", rotations, PLANAR_TWISTS[:, 3:5])
    np.testing.assert_allclose(rotated.numpy(), expected, rtol=1e-13, atol=1e-14)
