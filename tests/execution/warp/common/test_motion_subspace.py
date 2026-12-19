# ruff: noqa: E402
"""Compare directional actions to an independent series of adjoint matrices."""

import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

wp = pytest.importorskip("warp")

from soromox.execution.warp.common import jacobian_coefficients as coefficients
from soromox.execution.warp.common.motion_subspace import se2, se3
from soromox.execution.warp.common.se3 import Vec6d
from soromox.utils.motion_subspace import se2 as planar
from soromox.utils.motion_subspace import se3 as spatial
from tests.lie_algebra.test_jacobian_series import ANGLES, reference
from tests.utils.test_motion_subspace import _matrix_series_reference

DEVICE = "cuda:0" if os.environ.get("SOROMOX_TEST_CUDA") == "1" else "cpu"


@wp.kernel
def _planar(data: wp.array2d[wp.vec3d], out: wp.array2d[wp.vec3d]):
    i = wp.tid()
    v, a, c = se2.integrated_twist_directional_derivatives(
        data[i, 0], data[i, 1], data[i, 2], data[i, 4]
    )
    out[i, 0] = v
    out[i, 1] = a
    out[i, 2] = c
    out[i, 3] = se2.wrench_projection_directional_derivative(
        data[i, 0], data[i, 3], data[i, 4]
    )


@wp.kernel
def _spatial(data: wp.array2d[Vec6d], out: wp.array2d[Vec6d]):
    i = wp.tid()
    v, a, c = se3.integrated_twist_directional_derivatives(
        data[i, 0], data[i, 1], data[i, 2], data[i, 4]
    )
    out[i, 0] = v
    out[i, 1] = a
    out[i, 2] = c
    out[i, 3] = se3.wrench_projection_directional_derivative(
        data[i, 0], data[i, 3], data[i, 4]
    )


@pytest.mark.parametrize(
    "dim,kernel,vector,ops",
    [(3, _planar, wp.vec3d, planar), (6, _spatial, Vec6d, spatial)],
)
def test_motion_directions(dim, kernel, vector, ops):
    """Compare both groups, including pure translation and mixed branch inputs."""
    rng = np.random.default_rng(325)
    angles = np.array(
        [0.0, 1e-7, 0.0761, 0.0763, -0.3, 0.999, -1.001, 1.999, 2.0, -2.001, 2.9, 6.0]
    )
    data = rng.normal(size=(len(angles), 5, dim))
    axes = data[:, 0, : dim // 2]
    axes *= (angles / np.linalg.norm(axes, axis=1))[:, None]
    perturbation = rng.normal(size=data.shape)
    seed = rng.normal(size=(len(angles), 4, dim))
    inputs = wp.array(data, dtype=vector, device=DEVICE, requires_grad=True)
    out = wp.empty((len(angles), 4), dtype=vector, device=DEVICE, requires_grad=True)
    with wp.Tape() as tape:
        wp.launch(kernel, dim=len(data), inputs=[inputs], outputs=[out], device=DEVICE)
    tape.backward(grads={out: wp.array(seed, dtype=vector, device=DEVICE)})

    def evaluate(row):
        omega, v, a, w, d = row
        basis = jnp.eye(dim, dtype=row.dtype)
        *_, velocity, acceleration, bias = ops.integrated_twist_derivative_blocks(
            omega, basis, v, a, 0.0, d[:, None]
        )
        projection = ops.integrated_wrench_projection_jacobian(
            omega, basis, w, 0.0, d[:, None]
        )
        return jnp.stack((velocity, acceleration, bias, projection))[:, :, 0]

    # The planar subgroup occupies [wz, vx, vy] in a spatial twist.
    embed = np.eye(6)[:, [2, 3, 4]] if dim == 3 else np.eye(6)
    expected = []
    # Perturb all five inputs. The imaginary part checks differentiation
    # through the analytical derivatives, including third derivatives of T.
    for twist, v, a, wrench, direction in data + 1e-20j * perturbation:
        ref = _matrix_series_reference(
            1.0,
            np.eye(6),
            embed @ twist,
            np.zeros(6),
            embed @ v,
            embed @ a,
            embed @ wrench,
        )
        expected.append([embed.T @ block @ embed @ direction for block in ref[3:]])
    reference_blocks = np.asarray(expected)

    def pullback(row, cotangent):
        result, backward = jax.vjp(evaluate, row)
        return result, backward(cotangent)[0]

    with jax.enable_x64(True):
        actual, gradient = jax.jit(jax.vmap(pullback))(
            jnp.asarray(data), jnp.asarray(seed)
        )
    for result in (actual, out.numpy()):
        np.testing.assert_allclose(
            result, reference_blocks.real, atol=2e-12, rtol=2e-12
        )
    expected_slope = (seed * reference_blocks.imag).sum(axis=(1, 2)) / 1e-20
    for grad in (gradient, inputs.grad.numpy()):
        slope = (np.asarray(grad) * perturbation).sum(axis=(1, 2))
        np.testing.assert_allclose(slope, expected_slope, atol=3e-12, rtol=3e-12)


@wp.kernel
def _second_derivatives(angles: wp.array[wp.float64], out: wp.array2d[wp.float64]):
    i = wp.tid()
    z = angles[i]
    x = z * z
    cutoff = wp.float64(0.0)
    p = coefficients.planar_coefficients(z, cutoff)
    slopes = coefficients.planar_slopes(z, p)
    ddp = coefficients.planar_second_derivatives(z, cutoff, p, slopes)
    first = coefficients.spatial_left_jacobian_derivatives(x)
    second = coefficients.spatial_left_jacobian_second_derivatives(x, first)
    out[i, 0] = ddp[0]
    out[i, 1] = ddp[1]
    for k in range(4):
        out[i, k + 2] = second[k]


def test_second_derivatives():
    """Check the scalar factors even when contraction would hide an error."""
    out = wp.empty((len(ANGLES), 6), dtype=wp.float64, device=DEVICE)
    wp.launch(
        _second_derivatives,
        dim=len(ANGLES),
        inputs=[wp.array(np.array(ANGLES), dtype=wp.float64, device=DEVICE), out],
        device=DEVICE,
    )
    expected = np.stack([reference(t, 2)[1:] for t in ANGLES])
    np.testing.assert_allclose(out.numpy(), expected, rtol=3e-13)
