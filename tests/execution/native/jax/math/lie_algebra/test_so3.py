"""Rotation identities and derivatives under JAX transformations."""

import jax
import jax.numpy as jnp
import numpy as np

from soromox.execution.jax.math.lie_algebra import so3
from tests.execution.math_cases import AXIS, TWISTS, skew, transform


def test_rotation() -> None:
    """Check the exponential, vee and the exact tangent at zero."""
    with jax.enable_x64(True):
        rotations = jax.jit(jax.vmap(so3.exp))(jnp.asarray(TWISTS[:, :3]))
        np.testing.assert_allclose(
            rotations, [transform(x)[:3, :3] for x in TWISTS], atol=2e-14, rtol=0
        )
        _, tangent = jax.jvp(so3.exp, (jnp.zeros(3),), (jnp.asarray(AXIS),))
        np.testing.assert_allclose(tangent, skew(AXIS))
        np.testing.assert_allclose(so3.vee(tangent), AXIS)
