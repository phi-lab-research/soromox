"""Check planar rotations, poses and their spatial embedding."""

import jax
import jax.numpy as jnp
import numpy as np

from soromox.execution.jax.math.lie_algebra import se2, se3, so2
from tests.execution.math_cases import (
    PLANAR_DIRECTION,
    PLANAR_TWISTS,
    check_planar_maps,
    transform,
)


def test_planar_exponential() -> None:
    """Compare planar results and the embedded pose derivative with spatial motion."""
    with jax.enable_x64(True):
        twists = jnp.asarray(PLANAR_TWISTS)
        poses = jax.vmap(se2.exp_pose)(twists[:, 2:5])
        check_planar_maps(
            jax.vmap(so2.exp)(twists[:, 2]), poses, jax.vmap(se2.exp)(twists[:, 2:5])
        )
        np.testing.assert_allclose(
            jax.vmap(se3.from_planar_pose)(poses),
            [transform(xi) for xi in PLANAR_TWISTS],
            atol=2e-14,
            rtol=0,
        )
        direction = jnp.broadcast_to(PLANAR_DIRECTION, twists.shape)
        _, embedded_rate = jax.jvp(
            jax.vmap(lambda xi: se3.from_planar_pose(se2.exp_pose(xi[2:5]))),
            (twists,),
            (direction,),
        )
        _, spatial_rate = jax.jvp(jax.vmap(se3.exp), (twists,), (direction,))
        np.testing.assert_allclose(embedded_rate, spatial_rate, atol=2e-13, rtol=0)
