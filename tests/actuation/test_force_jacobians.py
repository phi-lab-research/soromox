"""Shared component Jacobians must preserve physical force laws and fallbacks."""

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest
from force_derivative_cases import build_model, inputs
from numpy.testing import assert_allclose

from soromox.actuation.core import Actuator, PassiveElement
from soromox.actuation.threadlike._derivatives import fixed_routing_length_derivatives
from soromox.autodiff import custom_jvp_mode
from soromox.systems import PCS, LinkSpec, PCSStructure

jax.config.update("jax_enable_x64", True)


def assert_tree(actual, expected, rtol=1e-8, atol=1e-9):
    for a, e in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        assert_allclose(a, e, rtol=rtol, atol=atol)


@pytest.mark.parametrize("family", ["pcs", "gvs"])
@pytest.mark.parametrize("kind", ["identity", "threadlike", "impedance", "mixed"])
def test_component_force_jacobians_match_primal_autodiff(family, kind, monkeypatch):
    model = build_model(family, kind, varying=family == "gvs", scaled=True)
    q, v, u, _ = inputs(model)
    with custom_jvp_mode(False):
        expected = jax.jit(
            jax.jacfwd(
                lambda q, v, u: (
                    model._actuation_force(q, u, v) - model.passive_force(q, v)
                ),
                argnums=(0, 1, 2),
            )
        )(q, v, u)
    calls = [0, 0]
    actuator_ad, passive_ad = Actuator.force_jacobians, PassiveElement.force_jacobians

    def actuator_fallback(*args):
        calls[0] += 1
        return actuator_ad(*args)

    def passive_fallback(*args):
        calls[1] += 1
        return passive_ad(*args)

    monkeypatch.setattr(Actuator, "force_jacobians", actuator_fallback)
    monkeypatch.setattr(PassiveElement, "force_jacobians", passive_fallback)
    actual = jax.jit(lambda q, v, u: model._applied_force_jacobians(q, v, u))(q, v, u)
    assert_tree(actual, expected)
    assert calls == ([2, 1] if kind == "mixed" else [0, 0])
    jax.clear_caches()


@pytest.mark.parametrize(
    "family,scaled", [("pcs", False), ("gvs", False), ("gvs", True)]
)
def test_fixed_routing_hessians_match_geometry_derivatives(family, scaled):
    model = build_model(family, "threadlike", varying=family == "gvs", scaled=scaled)
    q, _, _, _ = inputs(model)
    routing = model.actuators[0].transmission.routing
    length, gradient, hessian = jax.jit(
        lambda q: fixed_routing_length_derivatives(model, q, routing)
    )(q)
    assert_allclose(length, routing.path_lengths(model, q), rtol=1e-10, atol=1e-12)
    assert_allclose(
        gradient, routing.path_velocity_jacobian(model, q), rtol=1e-10, atol=1e-12
    )
    expected = jax.jacfwd(lambda q: routing.path_velocity_jacobian(model, q))(q)
    assert_allclose(hessian, expected, rtol=1e-8, atol=1e-10)
    direction = jnp.linspace(-0.2, 0.3, q.size)
    eps = 1e-5
    numerical = (
        routing.path_velocity_jacobian(model, q + eps * direction)
        - routing.path_velocity_jacobian(model, q - eps * direction)
    ) / (2 * eps)
    assert_allclose(hessian @ direction, numerical, rtol=1e-6, atol=1e-9)
    jax.clear_caches()


@pytest.mark.parametrize("family", ["pcs", "gvs"])
def test_full_dynamics_jacobians_with_mixed_laws(family):
    model = build_model(family, "mixed", segments=1)
    q, v, u, external = inputs(model)
    y = model.pack_state(q, v)
    with custom_jvp_mode(False):
        expected = jax.jit(
            jax.jacfwd(
                lambda y, u, f: model._forward_dynamics(0.0, y, (u, f)),
                argnums=(0, 1, 2),
            )
        )(y, u, external)
        actual = model.forward_dynamics_jacobians(0.0, y, (u, external))
    assert_tree(actual, expected, rtol=1e-7, atol=1e-8)
    assert_tree(
        model.forward_dynamics_state_jacobian(0.0, y, (u, external)),
        expected[0],
        rtol=1e-7,
        atol=1e-8,
    )
    jax.clear_caches()


def test_material_hook_does_not_assume_subclass_force_laws():
    class NonlinearMaterial(PCS):
        def elastic_force(self, q):
            return super().elastic_force(q) + q**3

    model = NonlinearMaterial.from_links(
        [
            LinkSpec.circular(
                length=0.1,
                radius=0.02,
                density=1000.0,
                young_modulus=2e3,
                shear_modulus=1e3,
                reference_strain=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            )
        ],
        structure=PCSStructure(num_gauss_points=5),
        backend="jax",
    )
    q, v, u, _ = inputs(model)
    assert model._material_force_jacobians(q, v) is None
    expected = jax.jacfwd(
        lambda q, v, u: model._actuation_force(q, u, v) - model.passive_force(q, v),
        argnums=(0, 1, 2),
    )(q, v, u)
    assert_tree(model._applied_force_jacobians(q, v, u), expected)
    jax.clear_caches()


def test_empty_component_collections():
    model = build_model("pcs", "empty", segments=1)
    q, v, u, _ = inputs(model)
    dq, dv, du = model._applied_force_jacobians(q, v, u)
    assert_allclose(dq, -model.K_active)
    assert_allclose(dv, -model.D_active)
    assert du.shape == (v.size, 0)


@pytest.mark.parametrize("family", ["pcs", "gvs"])
def test_component_force_jacobians_preserve_float32(family):
    model = build_model(family, "impedance", segments=1)
    model = jax.tree.map(
        lambda x: x.astype(jnp.float32) if eqx.is_inexact_array(x) else x, model
    )
    q, v, u, _ = (x.astype(jnp.float32) for x in inputs(model))
    actual = model._applied_force_jacobians(q, v, u)
    expected = jax.jacfwd(
        lambda q, v, u: model._actuation_force(q, u, v) - model.passive_force(q, v),
        argnums=(0, 1, 2),
    )(q, v, u)
    assert all(x.dtype == jnp.float32 for x in actual)
    assert_tree(actual, expected, rtol=2e-5, atol=2e-7)
    jax.clear_caches()


def test_host_force_override_uses_autodiff():
    class CustomActuation(PCS):
        def _actuation_matrix(self, q):
            return (1 + q[0] ** 2) * super()._actuation_matrix(q)

    model = CustomActuation.from_links(
        [
            LinkSpec.circular(
                length=0.1,
                radius=0.02,
                density=1000.0,
                young_modulus=2e3,
                shear_modulus=1e3,
                reference_strain=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            )
        ],
        structure=PCSStructure(num_gauss_points=5),
        backend="jax",
    )
    q, v, u, _ = inputs(model)
    expected = jax.jacfwd(
        lambda q, v, u: model._actuation_force(q, u, v), argnums=(0, 1, 2)
    )(q, v, u)
    assert_tree(model._actuation_force_jacobians(q, v, u), expected)
    assert_tree(model.actuation_force_derivative_u(q, u, v), expected[2])
    jax.clear_caches()


def test_collapsed_path_preserves_safe_normalization():
    model = build_model("pcs", "threadlike", segments=1, full=True)
    routing = model.actuators[0].transmission.routing
    routing = routing.update_params(slope=jnp.zeros_like(routing.params.slope))
    q = -model.xi_ref
    _, gradient, hessian = fixed_routing_length_derivatives(model, q, routing)
    assert_allclose(gradient, 0)
    assert_allclose(hessian, 0)
    expected = jax.jacfwd(lambda q: routing.path_velocity_jacobian(model, q))(q)
    assert_tree(hessian, expected)
    jax.clear_caches()
