"""Check coefficient accuracy independently of the backend tables."""

from fractions import Fraction
from math import factorial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from soromox.utils.lie_algebra import se2, se3

ANGLES = (
    0.0,
    1e-6,
    0.049,
    0.0761,
    0.0763,
    0.1,
    0.499,
    0.501,
    0.999,
    1.0,
    1.001,
    1.999,
    2.0,
    2.001,
    2.9,
    3.0,
    3.1,
)


def reference(angle, order):
    """Differentiate the unreduced sine and cosine expansions in x = angle²."""
    x = Fraction(angle) ** 2
    result = [Fraction(0)] * 7
    for k in range(order, 36):
        power = (-1) ** k * x ** (k - order) * factorial(k) / factorial(k - order)
        sinc, cosc, tanc, fourth, fifth = (
            power / factorial(2 * k + n) for n in range(1, 6)
        )
        terms = (
            sinc,
            cosc,
            tanc,
            (4 * cosc - sinc) / 2,
            (5 * tanc - cosc) / 2,
            (tanc - 2 * fourth) / 2,
            (fourth - 3 * fifth) / 2,
        )
        result = [a + b for a, b in zip(result, terms, strict=True)]
    return np.asarray(result, dtype=float)


@pytest.mark.parametrize("eps", [0.0, 3.0])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_jacobian_series(dtype, eps):
    """Cover both signs, both cutoffs and the user override."""

    def evaluate(t):
        p, dp = se2._left_jacobian_coefficients_and_x_derivatives(t, eps)
        c, dc, ddc = se3._left_jacobian_coefficients_with_x_derivatives(t * t, eps)
        return jnp.array((*p, *c)), jnp.array((*dp, *dc)), jnp.array(ddc)

    with jax.enable_x64(True):
        angles = jnp.asarray(ANGLES, dtype=dtype)
        result = jax.jit(jax.vmap(evaluate))(jnp.concatenate([angles, -angles]))
        for order, values in enumerate(result):
            expected = np.stack([reference(float(t), order) for t in angles])
            if order == 2:
                expected = expected[:, 3:]
            assert values.dtype == dtype
            np.testing.assert_allclose(
                values,
                np.tile(expected, (2, 1)),
                rtol=3e-4 if dtype == jnp.float32 else 3e-13,
            )


@pytest.mark.parametrize("group,n", [(se2, 3), (se3, 6)])
def test_requested_cutoff_preserves_derivatives(group, n):
    """An enlarged cutoff must also give the derivative of the public value."""
    with jax.enable_x64(True):
        direction = jnp.linspace(1.0, 0.1, n)

        def check(t):
            xi = direction.at[0].set(t)
            if n == 6:
                xi = xi.at[1:3].set(0.0)
            expected = jax.jvp(
                lambda x: group.left_jacobian(x, 3.0), (xi,), (direction,)
            )[1]
            return group.left_jacobian_directional_derivative(
                xi, direction, 3.0
            ), expected

        actual, expected = jax.jit(jax.vmap(check))(jnp.asarray(ANGLES))
        np.testing.assert_allclose(actual, expected, atol=3e-14, rtol=3e-14)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_spatial_blocks_match_adjoint_powers(dtype):
    """Check the compact value path against the full polynomial for general twists."""
    with jax.enable_x64(True):

        def check(xi):
            value, slope = jax.jvp(lambda x: se3.left_jacobian(x, 0.0), (xi,), (xi,))
            bundled, derivative = se3.left_jacobian_and_directional_derivative(
                xi, xi, 0.0
            )
            return jnp.stack((value, slope)), jnp.stack((bundled, derivative))

        rng = np.random.default_rng(307)
        twists = rng.normal(size=(len(ANGLES), 6))
        twists[:, :3] *= (np.array(ANGLES) / np.linalg.norm(twists[:, :3], axis=1))[
            :, None
        ]
        actual, expected = jax.jit(jax.vmap(check))(jnp.asarray(twists, dtype=dtype))
        tol = 2e-6 if dtype == jnp.float32 else 5e-14
        np.testing.assert_allclose(actual, expected, atol=tol, rtol=tol)


def tangent_reference(xi, rate):
    """Extract planar or spatial tangent and rate from the unreduced matrix series."""
    from tests.utils.test_motion_subspace import _matrix_series_reference

    embed = np.eye(6)[:, [2, 3, 4]] if len(xi) == 3 else np.eye(6)
    zero = np.zeros(6)
    _, tangent, derivative, *_ = _matrix_series_reference(
        1.0, np.eye(6), embed @ xi, zero, embed @ rate, zero, zero
    )
    return embed.T @ tangent @ embed, embed.T @ derivative @ embed


@pytest.mark.parametrize("group,n", [(se2, 3), (se3, 6)])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_left_jacobian_reverse_and_mixed_autodiff(group, n, dtype):
    """Check reverse mode and Hessian products against a complex step in the series."""
    rng = np.random.default_rng(307)
    twists = rng.normal(size=(len(ANGLES), n))
    axes = twists[:, : n // 2]
    axes *= (np.asarray(ANGLES) / np.linalg.norm(axes, axis=1))[:, None]
    rates, directions = rng.normal(size=(2, *twists.shape))
    weights = rng.normal(size=(n, n))

    def check(xi, rate, direction):
        def loss(x):
            return jnp.sum(group.left_jacobian(x, 0.0) * jnp.asarray(weights, dtype))

        gradient, product = jax.jvp(jax.grad(loss), (xi,), (rate,))
        return gradient @ direction, product @ direction

    with jax.enable_x64(True):
        inputs = [jnp.asarray(x, dtype) for x in (twists, rates, directions)]
        actual = jax.jit(jax.vmap(check))(*inputs)
        expected = []
        for xi, rate, direction in zip(*map(np.asarray, inputs), strict=True):
            perturbed = xi.astype(float) + 1e-20j * direction.astype(float)
            terms = tangent_reference(perturbed, rate.astype(float))
            expected.append([np.sum(weights * term.imag) / 1e-20 for term in terms])
        tol = 1e-5 if dtype == jnp.float32 else 1e-12
        np.testing.assert_allclose(
            np.stack(actual, axis=1), expected, atol=tol, rtol=tol
        )
