"""Shared dynamics matrix APIs compose derivative modes and physical components."""

import jax
import jax.numpy as jnp
import pytest
from numpy.testing import assert_allclose

from soromox.actuation.core import IdentityActuator
from soromox.autodiff import custom_jvp_mode
from soromox.systems import (
    GVS,
    PCS,
    GVSSegment,
    JointSpec,
    LinkSpec,
    PCSStructure,
    StrainBasisSpec,
)

jax.config.update("jax_enable_x64", True)


def _model(family, kind):
    link = LinkSpec.circular(
        length=0.1,
        radius=0.02,
        density=1000.0,
        young_modulus=2e3,
        shear_modulus=1e3,
        material_damping_coefficient=0.01,
        reference_strain=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
    )
    if family == "pcs":
        robot = PCS.from_links(
            [link],
            structure=PCSStructure(
                num_gauss_points=5,
                strain_selector=jnp.array([False, False, True, True, False, False]),
            ),
            floating_base=kind == "floating",
            backend="jax",
        )
    else:
        robot = GVS.from_segments(
            [
                GVSSegment(
                    link=link,
                    joint=JointSpec.fixed(),
                    basis=StrainBasisSpec(
                        type="legendre",
                        strain_selector=("kappa_z", "sigma_x"),
                        basis_order=0,
                    ),
                    num_gauss_points=5,
                )
            ],
            floating_base=kind == "floating",
            backend="jax",
        )
    if kind == "custom_inertia":
        robot = robot.update_link_params(tip_inertia=0.01 * jnp.eye(6)[None])
    return robot


@pytest.mark.parametrize("family", ["pcs", "gvs"])
@pytest.mark.parametrize("kind", ["standard", "floating", "custom_inertia"])
@pytest.mark.parametrize("enabled", [False, True])
def test_full_jacobians_follow_mode_and_preserve_components(
    family, kind, enabled, monkeypatch
):
    model = _model(family, kind)
    q = jnp.full(model.num_coordinates, 0.02)
    if model.floating_base:
        q = q.at[:4].set(jnp.array([0.12, -0.2, 0.1, 1.1]))
    v = jnp.full(model.num_velocities, 0.01)
    u = jnp.full(model.num_actuators, 0.03)
    external = jnp.full(model.num_velocities, 0.01)
    y = model.pack_state(q, v)
    with custom_jvp_mode(False):
        expected = jax.jit(
            jax.jacfwd(
                lambda y, u, f: model._forward_dynamics(0.0, y, (u, f)),
                argnums=(0, 1, 2),
            )
        )(y, u, external)
    jax.clear_caches()
    calls = []
    original = IdentityActuator.force_jacobians

    def force_blocks(*args):
        calls.append(True)
        return original(*args)

    def forbidden(*args, **kwargs):
        raise AssertionError("The selected derivative mode used an unexpected path")

    monkeypatch.setattr(
        IdentityActuator, "force_jacobians", force_blocks if enabled else forbidden
    )
    if enabled:
        monkeypatch.setattr(type(model), "_forward_dynamics", forbidden)
    else:
        monkeypatch.setattr(type(model), "_inertial_force_jacobians", forbidden)
    with custom_jvp_mode(enabled):
        actual = model.forward_dynamics_jacobians(0.0, y, (u, external))
        state = model.forward_dynamics_state_jacobian(0.0, y, (u, external))
    assert bool(calls) is enabled
    for a, e in zip((*actual, state), (*expected, expected[0]), strict=True):
        assert jnp.all(jnp.isfinite(a))
        assert_allclose(a, e, rtol=1e-7, atol=1e-7)
    jax.clear_caches()
