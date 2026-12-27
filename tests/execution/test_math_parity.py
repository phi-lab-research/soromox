"""Compare JAX and Warp on identical spatial coordinates."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import warp as wp

from soromox.execution.jax.math.lie_algebra import se3, so3
from tests.execution.math_cases import TWISTS
from tests.execution.native.warp.math.lie_algebra.samples import samples


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_exponential_maps(device: str) -> None:
    """Compare direct rotations and homogeneous transformations.

    Args:
        device: Warp device alias.
    """
    if device != "cpu" and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    rotations, poses, _, _ = samples(device)
    with jax.enable_x64(True), jax.default_device(jax.devices("cpu")[0]):
        twists = jnp.asarray(TWISTS)
        np.testing.assert_allclose(
            rotations, jax.vmap(so3.exp)(twists[:, :3]), rtol=0, atol=2e-14
        )
        np.testing.assert_allclose(poses, jax.vmap(se3.exp)(twists), rtol=0, atol=2e-14)
