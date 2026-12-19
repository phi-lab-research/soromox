"""Planar motion subspaces with constant and configuration dependent bases."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from soromox.utils.lie_algebra import se2
from soromox.utils.motion_subspace import (
    motion_subspace_with_derivatives,
    motion_subspace_wrench_jacobian,
)


@pytest.mark.parametrize("theta", [0.0, -0.0763, 1.999, 2.001])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_planar_motion_subspace(theta, dtype):
    """Compare non-square bases and directional contractions with autodiff."""
    with jax.enable_x64(True):
        B = jnp.array([[1.0, 0.3], [0.2, -0.1], [-0.6, 0.7]], dtype=dtype)
        q = jnp.zeros(2, dtype=dtype)
        v = jnp.array([0.5, -0.1], dtype=dtype)
        a = jnp.array([-0.2, 0.6], dtype=dtype)
        wrench = jnp.array([1.0, 0.3, -0.5], dtype=dtype)
        omega = jnp.array([theta, 0.7, -0.2], dtype=dtype)
        seeds = jnp.stack([a, v, -a], axis=1)

        def S(position):
            return se2.left_jacobian(omega + B @ position, 0.0) @ B

        def rate(position):
            return jax.jvp(S, (position,), (v,))[1]

        g, s, sd, dv, da = motion_subspace_with_derivatives(
            omega, B, v, a, eps=0.0, q_directions=seeds
        )
        projection = motion_subspace_wrench_jacobian(
            omega, B, wrench, eps=0.0, twist_directions=B @ seeds
        )
        expected = (
            se2.exp(omega, 0.0),
            S(q),
            rate(q),
            jax.jacfwd(lambda x: S(x) @ v)(q) @ seeds,
            jax.jacfwd(lambda x: S(x) @ a + rate(x) @ v)(q) @ seeds,
            jax.jacfwd(lambda x: S(x).T @ wrench)(q) @ seeds,
        )
        tol = 3e-6 if dtype == jnp.float32 else 1e-12
        for actual, ref in zip((g, s, sd, dv, da, projection), expected, strict=True):
            assert actual.dtype == dtype
            np.testing.assert_allclose(actual, ref, rtol=tol, atol=tol)


def test_planar_changing_basis():
    """Exercise the mixed derivative and bracket contribution to effort."""
    with jax.enable_x64(True):
        b1 = jnp.array([[1.0, -0.3], [0.8, 0.1], [-0.5, 0.7]])
        b2 = jnp.array([[-0.2, 0.1], [0.4, -0.3], [0.9, 0.7]])
        q = jnp.array([0.3, -0.5])
        v = jnp.array([0.15, -0.4])
        a = jnp.array([0.06, 0.3])
        w = jnp.array([0.55, -0.2, 0.8])

        def twist(x):
            return b1 @ x + 0.3 * se2.small_adjoint(b1 @ x) @ (b2 @ x)

        basis = jax.jacfwd(twist)

        def subspace(x):
            return se2.left_jacobian(twist(x), 0.0) @ basis(x)

        def acceleration(x):
            return subspace(x) @ a + jax.jvp(subspace, (x,), (v,))[1] @ v

        result = motion_subspace_with_derivatives(
            twist(q),
            basis(q),
            v,
            a,
            eps=0.0,
            basis_dot=jax.jvp(basis, (q,), (v,))[1],
            basis_acceleration=jax.jvp(basis, (q,), (a,))[1],
        )
        projection = motion_subspace_wrench_jacobian(
            twist(q), basis(q), w, eps=0.0, hessian_factors=(0.3, b1, b2)
        )
        np.testing.assert_allclose(
            result[-1], jax.jacfwd(acceleration)(q), atol=1e-12, rtol=1e-12
        )
        np.testing.assert_allclose(
            projection,
            jax.jacfwd(lambda x: subspace(x).T @ w)(q),
            atol=1e-12,
            rtol=1e-12,
        )
