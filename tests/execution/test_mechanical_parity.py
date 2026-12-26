"""Check nonzero strain, angular inertia, velocity bias and attachment offsets."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import warp as wp

from soromox import model as sm
from tests.cases.mechanisms import filtered_flexor


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_spatial_motion(device):
    """Compare all six strain components and both moving sensor locations."""
    if device != "cpu" and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    spec = filtered_flexor().with_actuators()
    frame = spec.root.frame(s=(0.075, 0.08), offset_yz=(0.001, -0.002))
    payload = sm.InertiaSpec(
        "sensor",
        frame,
        0.05,
        com=(0.01, 0, 0.003),
        inertia_com=sm.diagonal_inertia(1e-5, 2e-5, 2e-5),
    )
    model = spec.with_inertias(payload).build(
        spatial_discretization=sm.GVS.legendre(order=0)
    )
    q = np.array(
        [[0.4, 2.0, -1.0, 0.02, 0.03, 0.01], [0.1, -0.3, 0.2, 0.01, 0.05, 0.02]]
    )
    v = np.array([[1.0, 2.0, 1.0, 0.4, 0.2, 0.1], [-0.7, 0.3, 0.6, 0.1, 0.2, 0.3]])
    with jax.enable_x64(True), jax.default_device(jax.devices("cpu")[0]):
        j = model.prepare(backend="jax", num_worlds=2, device="cpu", dtype="float64")
        w = model.prepare(backend="warp", num_worlds=2, device=device, dtype="float64")
        jp = j.parameters().at[spec.root].set(cross_section_angle=jnp.array([0.3]))
        wp_params = (
            w.parameters()
            .at[spec.root]
            .set(cross_section_angle=wp.array([0.3], dtype=wp.float64, device=device))
        )
        jx = j.state(jp, q=jnp.asarray(q), v=jnp.asarray(v))
        wx = w.state(
            wp_params, q=wp.array(q, device=device), v=wp.array(v, device=device)
        )
        for name in (
            "forward_kinematics",
            "jacobian",
            "inertia_matrix",
            "gravity_force",
            "coriolis_force",
            "passive_force",
            "forward_dynamics",
        ):
            args = (frame,) if name in ("forward_kinematics", "jacobian") else ()
            expected = j.query(name)(jp, jx, *args)
            actual = w.query(name)(wp_params, wx, *args)
            np.testing.assert_allclose(
                actual.numpy(),
                np.asarray(expected),
                rtol=2e-8,
                atol=1e-11,
                err_msg=name,
            )

        jt = j.dynamics_terms(jp, jx)
        wt = w.dynamics_terms(wp_params, wx)
        for field in (
            "inertia_matrix",
            "coriolis_force",
            "gravity_force",
            "passive_force",
        ):
            np.testing.assert_allclose(
                getattr(wt, field).numpy(),
                np.asarray(getattr(jt, field)),
                rtol=2e-8,
                atol=1e-11,
            )
        desired = np.array([[0.1, 0.2, 0.3, -0.1, -0.2, -0.3]])
        np.testing.assert_allclose(
            w.inverse_dynamics(wp_params, wx, wp.array(desired, device=device)).numpy(),
            np.asarray(j.inverse_dynamics(jp, jx, jnp.asarray(desired))),
            rtol=2e-8,
            atol=1e-11,
        )
