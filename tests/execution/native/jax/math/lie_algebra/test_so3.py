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


def test_rotation_angle() -> None:
    """Keep the angle and its derivative finite inside the regularized interval."""
    with jax.enable_x64(True):
        vectors = jnp.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.125], [0.0, 0.0, 0.5]])
        angles, gradients = jax.vmap(
            jax.value_and_grad(so3.rotation_angle), in_axes=(0, None)
        )(vectors, 0.125)
        np.testing.assert_array_equal(so3.rotation_angle(vectors[1, :, None]), 0.125)
        np.testing.assert_array_equal(angles, [0.0, 0.0, 0.5])
        np.testing.assert_array_equal(gradients, np.diag([0.0, 0.0, 1.0]))


def test_rotation_logarithm() -> None:
    """Recover principal rotations and the exact tangent at identity."""
    with jax.enable_x64(True):
        vectors = jnp.asarray(TWISTS[:-1, :3])
        rotations = jax.vmap(so3.exp)(vectors)
        np.testing.assert_allclose(
            jax.jit(jax.vmap(so3.log))(rotations), vectors, atol=2e-14
        )
        _, tangent = jax.jvp(so3.log, (jnp.eye(3),), (jnp.asarray(skew(AXIS)),))
        np.testing.assert_allclose(tangent, AXIS)
        assert jnp.isnan(so3.log(jnp.diag(jnp.array([1.0, -1.0, -1.0])))).all()
