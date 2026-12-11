"""Standalone queries share dynamics recurrences and component derivative blocks."""

import jax
import jax.numpy as jnp
import pytest
from actuation.test_force_jacobians import _build_model, _inputs, assert_tree

from soromox import custom_jvp_mode
from soromox.actuation import (
    RoutingSpanParams,
    StraightSpanRouting,
    ThreadlikeActuator,
    ThreadlikeImpedance,
)
from soromox.actuation.core import Actuator, PassiveElement
from soromox.systems import PCSStructure, SoftRobot

jax.config.update("jax_enable_x64", True)


@pytest.fixture
def full_precision_products():
    """Isolate float32 cancellation from reduced-precision GPU matrix products."""
    with jax.default_matmul_precision("highest"):
        yield


def _model(family, floating, kind):
    model = _build_model(
        family,
        "mixed" if kind == "mixed" else "impedance",
        segments=1,
        floating=floating,
    )
    if kind == "euclidean":
        offset = jnp.array([[0.0, 0.01, 0.003]])
        routing = StraightSpanRouting(
            RoutingSpanParams(offset, offset, (0,), (0,), (0,))
        )
        model = type(model)(
            model.params,
            model.structure
            if family == "gvs"
            else PCSStructure(
                num_gauss_points=5,
                strain_selector=jnp.array([False, False, True, True, False, False]),
            ),
            floating_base=floating,
            actuators=ThreadlikeActuator.tendons(routing),
            passive_elements=(
                ThreadlikeImpedance(
                    routing=routing,
                    stiffness=jnp.array([4.0]),
                    damping=jnp.array([0.03]),
                    rest_length=jnp.array([0.1]),
                ),
            ),
            backend="jax",
        )
    # Off-centre full tip inertia exercises the same recurrence in standalone queries.
    from soromox.utils.lie_algebra import so3

    transform = jnp.eye(6).at[3:, :3].set(-so3.skew(jnp.array([0.01, -0.02, 0.03])))
    return model.update_link_params(tip_inertia=(0.001 * transform.T @ transform)[None])


def _queries(model, q, qd, u):
    return (
        model.inertia_matrix(q),
        model.gravitational_force(q),
        model.actuation_force(q, u, qd),
        model.elastic_force(q),
        model.passive_force(q, qd),
        model.potential_force(q),
    )


@pytest.mark.parametrize("family", ["pcs", "gvs"])
@pytest.mark.parametrize("floating", [False, True])
@pytest.mark.parametrize("kind", ["material", "euclidean", "mixed"])
def test_standalone_products_matrices_and_dispatch(family, floating, kind, monkeypatch):
    model = _model(family, floating, kind)
    q, qd, u, _ = _inputs(model)
    if floating:
        q = q.at[:4].set(jnp.array([0.1, -0.2, 0.15, 1.1]))
    inputs = (q, qd, u)
    directions = tuple(jnp.full_like(x, 0.01) for x in inputs)

    def evaluate(q, qd, u):
        def fn(q, qd, u):
            return _queries(model, q, qd, u)

        primal, direction = jax.jvp(fn, (q, qd, u), directions)
        pullback = jax.vjp(fn, q, qd, u)[1](jax.tree.map(jnp.ones_like, primal))
        matrices = jax.jacfwd(fn, argnums=(0, 1, 2))(q, qd, u)
        helpers = (
            model.elastic_force_derivative_q(q),
            model.damping_force_derivatives(q, qd),
        )
        return primal, direction, pullback, matrices, helpers

    jax.clear_caches()
    with custom_jvp_mode(False):
        expected = jax.jit(evaluate)(*inputs)
    jax.clear_caches()
    calls = [0, 0, 0]
    term = type(model)._dynamics_terms_with_state_pushforward
    actuator = SoftRobot.actuation_force_jacobians
    passive = SoftRobot.passive_force_jacobians

    def terms(*args):
        calls[0] += 1
        return term(*args)

    def actuation(*args):
        calls[1] += 1
        return actuator(*args)

    def passives(*args):
        calls[2] += 1
        return passive(*args)

    def forbidden(*args, **kwargs):
        raise AssertionError("Supported component used the AD fallback")

    monkeypatch.setattr(type(model), "_dynamics_terms_with_state_pushforward", terms)
    monkeypatch.setattr(SoftRobot, "actuation_force_jacobians", actuation)
    monkeypatch.setattr(SoftRobot, "passive_force_jacobians", passives)
    if kind != "mixed":
        monkeypatch.setattr(Actuator, "force_jacobians", forbidden)
        monkeypatch.setattr(PassiveElement, "force_jacobians", forbidden)
    with custom_jvp_mode(True):
        actual = jax.jit(evaluate)(*inputs)
    assert_tree(actual, expected, rtol=3e-6, atol=2e-7)
    assert all(calls)
    jax.clear_caches()


@pytest.mark.parametrize("family", ["pcs", "gvs"])
def test_standalone_mixed_parameter_directions_use_ad(family, monkeypatch):
    model = _model(family, True, "material")
    q, qd, u, _ = _inputs(model)
    q = q.at[:4].set(jnp.array([0.1, -0.2, 0.15, 1.1]))

    def parameterized(scale, q, u):
        updated = model.update_link_params(
            density=scale
            * (
                model.params._pack(model.structure).link
                if hasattr(model.params, "segments")
                else model.params.link
            ).density,
            stiffness=scale
            * (
                model.params._pack(model.structure).link
                if hasattr(model.params, "segments")
                else model.params.link
            ).stiffness,
        )
        return _queries(updated, q, qd, u)

    def evaluate(scale, q, u):
        return jax.jvp(
            parameterized,
            (scale, q, u),
            (jnp.array(0.02), jnp.full_like(q, 0.01), jnp.full_like(u, 0.03)),
        )

    inputs = (jnp.array(1.0), q, u)
    jax.clear_caches()
    with custom_jvp_mode(False):
        expected = jax.jit(evaluate)(*inputs)
    jax.clear_caches()

    def forbidden(*args, **kwargs):
        raise AssertionError(
            "Parameter directions entered state-only analytical blocks"
        )

    monkeypatch.setattr(
        type(model), "_dynamics_terms_with_state_pushforward", forbidden
    )
    monkeypatch.setattr(SoftRobot, "actuation_force_jacobians", forbidden)
    monkeypatch.setattr(SoftRobot, "passive_force_jacobians", forbidden)
    with custom_jvp_mode(True):
        actual = jax.jit(evaluate)(*inputs)
    assert_tree(actual, expected, rtol=3e-6, atol=2e-7)
    jax.clear_caches()


@pytest.mark.parametrize("family", ["pcs", "gvs"])
@pytest.mark.parametrize("floating", [False, True])
def test_default_gravity_preserves_primal_and_derivative(family, floating):
    model = _build_model(family, "empty", segments=1, floating=floating)
    q, _, _, _ = _inputs(model)
    if floating:
        q = q.at[:4].set(jnp.array([0.1, -0.2, 0.15, 1.1]))
    direction = jnp.linspace(-0.02, 0.01, q.size)
    with custom_jvp_mode(False):
        expected = jax.jit(
            lambda q: jax.jvp(model._gravitational_force, (q,), (direction,))
        )(q)
    jax.clear_caches()
    with custom_jvp_mode(True):
        actual = jax.jit(
            lambda q: jax.jvp(model.gravitational_force, (q,), (direction,))
        )(q)
    assert_tree(actual, expected, rtol=2e-7, atol=2e-9)
    jax.clear_caches()


@pytest.mark.parametrize("family", ["pcs", "gvs"])
@pytest.mark.parametrize("kind", ["material", "euclidean"])
def test_damping_derivatives_preserve_float32_with_large_stiffness(
    family, kind, monkeypatch, full_precision_products
):
    import equinox as eqx

    model = _model(family, True, kind)
    model = model.update_link_params(
        stiffness=1e12
        * (
            model.params._pack(model.structure).link
            if hasattr(model.params, "segments")
            else model.params.link
        ).stiffness
    )
    model = jax.tree.map(
        lambda x: x.astype(jnp.float32) if eqx.is_inexact_array(x) else x, model
    )
    q, qd, _, _ = (x.astype(jnp.float32) for x in _inputs(model))
    q = q.at[:4].set(jnp.array([0.1, -0.2, 0.15, 1.1], dtype=jnp.float32))
    qd = 100 * qd
    with custom_jvp_mode(False):
        expected = jax.jit(
            jax.jacfwd(lambda q, qd: model.damping_matrix(q) @ qd, argnums=(0, 1))
        )(q, qd)
    jax.clear_caches()

    def forbidden(*args, **kwargs):
        raise AssertionError("Supported damping used component AD")

    monkeypatch.setattr(PassiveElement, "damping_force_jacobians", forbidden)
    with custom_jvp_mode(True):
        actual = model.damping_force_derivatives(q, qd)
    assert all(x.dtype == jnp.float32 for x in actual)
    assert jnp.max(jnp.abs(expected[0])) > 1e-7
    assert_tree(actual, expected, rtol=3e-5, atol=1e-8)
    jax.clear_caches()


@pytest.mark.parametrize("family", ["pcs", "gvs"])
def test_disabled_mode_skips_standalone_analytical_rules(family, monkeypatch):
    model = _model(family, False, "material")
    q, qd, u, _ = _inputs(model)

    def forbidden(*args, **kwargs):
        raise AssertionError("Disabled mode entered an analytical rule")

    monkeypatch.setattr(
        type(model), "_dynamics_terms_with_state_pushforward", forbidden
    )
    monkeypatch.setattr(SoftRobot, "actuation_force_jacobians", forbidden)
    monkeypatch.setattr(SoftRobot, "passive_force_jacobians", forbidden)
    jax.clear_caches()
    with custom_jvp_mode(False):
        actual = jax.jit(jax.jacfwd(lambda q: _queries(model, q, qd, u)))(q)
    assert all(jnp.all(jnp.isfinite(x)) for x in jax.tree.leaves(actual))
    jax.clear_caches()
