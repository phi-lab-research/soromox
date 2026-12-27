"""Compare exponential maps and spatial accelerations at identical coordinates."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import warp as wp

from soromox.execution.jax.math.lie_algebra import se2, se3, so3
from tests.execution.math_cases import (
    COORDINATE_ACCELERATION,
    DIRECTION,
    PLANAR_DIRECTION,
    PLANAR_TWISTS,
    TWISTS,
)
from tests.execution.native.warp.math.lie_algebra.samples import samples


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("is_planar", [False, True])
def test_exponential_maps(device: str, is_planar: bool) -> None:
    """Compare Warp acceleration with JAX differentiation of the spatial twist.

    Args:
        device: Warp device alias.
        is_planar: Use local SE(2) increments when true.
    """
    if device != "cpu" and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    rotations, poses, actions, _, accelerations = samples(device, is_planar=is_planar)
    coordinates = PLANAR_TWISTS if is_planar else TWISTS
    xi_dot = PLANAR_DIRECTION if is_planar else DIRECTION

    def spatial_twist(xi: jax.Array, rate: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Recover the spatial twist from the pose and its time derivative.

        Args:
            xi: Angular first exponential coordinates.
            rate: Coordinate velocity in the same order.

        Returns:
            Spatial twist and the corresponding homogeneous transform.
        """
        if is_planar:
            pose, pose_dot = jax.jvp(se2.exp, (xi[2:5],), (rate[2:5],))
        else:
            pose, pose_dot = jax.jvp(se3.exp, (xi,), (rate,))
        spin = pose_dot[:3, :3] @ pose[:3, :3].T
        linear = pose_dot[:3, 3] - spin @ pose[:3, 3]
        return jnp.concatenate((so3.vee(spin), linear)), pose

    with jax.enable_x64(True), jax.default_device(jax.devices("cpu")[0]):
        xi = jnp.asarray(coordinates)
        rates = jnp.broadcast_to(xi_dot, xi.shape)
        velocities, derivatives, transforms = jax.jvp(
            jax.vmap(spatial_twist),
            (xi, rates),
            (rates, jnp.broadcast_to(COORDINATE_ACCELERATION, xi.shape)),
            has_aux=True,
        )
        np.testing.assert_allclose(
            rotations, jax.vmap(so3.exp)(xi[:, :3]), rtol=0, atol=2e-14
        )
        np.testing.assert_allclose(poses, transforms, rtol=0, atol=2e-14)
        np.testing.assert_allclose(actions, velocities, rtol=0, atol=1e-12)
        np.testing.assert_allclose(accelerations, derivatives, rtol=0, atol=1e-12)
