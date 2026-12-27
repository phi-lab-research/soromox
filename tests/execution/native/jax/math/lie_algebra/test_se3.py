"""Spatial exponential values and left Jacobian actions."""

import jax
import jax.numpy as jnp
import numpy as np

from soromox.execution.jax.math.lie_algebra import se3, so3
from tests.execution.math_cases import (
    DIRECTION,
    TWISTS,
    left_jacobian_action_and_derivative,
    transform,
)


def test_spatial_exponential() -> None:
    """Recover spatial velocities from the derivative of each transform."""
    with jax.enable_x64(True):
        twists = jnp.asarray(TWISTS)
        poses, rates = jax.jvp(
            jax.vmap(se3.exp), (twists,), (jnp.broadcast_to(DIRECTION, twists.shape),)
        )
        np.testing.assert_allclose(
            poses, [transform(x) for x in TWISTS], atol=2e-14, rtol=0
        )
        for xi, pose, rate in zip(TWISTS, poses, rates, strict=True):
            omega = rate[:3, :3] @ pose[:3, :3].T
            motion = jnp.concatenate(
                (so3.vee(omega), rate[:3, 3] - omega @ pose[:3, 3])
            )
            np.testing.assert_allclose(
                motion,
                left_jacobian_action_and_derivative(
                    xi, DIRECTION, DIRECTION, np.zeros(6)
                )[0],
                atol=1e-12,
                rtol=0,
            )
