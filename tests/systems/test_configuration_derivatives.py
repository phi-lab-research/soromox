"""Shared coordinate-rate derivatives, including quaternion and override semantics."""

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest
from numpy.testing import assert_allclose
from systems.test_dynamics_jacobians import _model
from systems.test_soft_robot import _planar_robot

from soromox import custom_jvp_mode
from soromox.systems import SoftRobot, _configuration
from soromox.utils.array_math import broadcast_leading_axes
from soromox.utils.geometry.rotations import quaternion_multiply

jax.config.update("jax_enable_x64", True)


def _inputs(model, dtype=jnp.float64):
    q = jnp.linspace(-0.1, 0.2, model.num_coordinates, dtype=dtype)
    if model.floating_base and not model.is_planar:
        # Non-unit, negative scalar: derivatives must not normalize this quaternion.
        q = q.at[:4].set(jnp.array([0.2, -0.3, 0.4, -1.2], dtype=dtype))
    qd = jnp.linspace(-0.3, 0.4, model.num_velocities, dtype=dtype)
    return q, qd


def _reference(model, q, qd):
    q, qd = broadcast_leading_axes(q, qd)
    if not model.floating_base or model.is_planar:
        return qd
    omega = jnp.concatenate((qd[..., :3], jnp.zeros_like(qd[..., :1])), axis=-1)
    return jnp.concatenate(
        (0.5 * quaternion_multiply(omega, q[..., :4]), qd[..., 3:]), -1
    )


def _assert_tree(actual, expected, dtype=jnp.float64):
    tol = 3e-6 if dtype == jnp.float32 else 1e-10
    for a, e in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        assert_allclose(a, e, rtol=tol, atol=tol)


def _products(fn, q, qd):
    dq, dqd = 0.2 * q, -0.1 * qd
    return (
        jax.jvp(fn, (q, qd), (dq, dqd)),
        jax.jvp(lambda q: fn(q, qd), (q,), (dq,)),
        jax.jvp(lambda qd: fn(q, qd), (qd,), (dqd,)),
        jax.vjp(fn, q, qd)[1](jnp.ones_like(fn(q, qd))),
        jax.jacfwd(fn, argnums=(0, 1))(q, qd),
        jax.jacrev(fn, argnums=(0, 1))(q, qd),
        jax.jacfwd(jax.jacrev(fn, argnums=0), argnums=1)(q, qd),
    )


@pytest.mark.parametrize("family", ["pcs", "gvs"])
@pytest.mark.parametrize("floating", [False, True])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_products_blocks_and_broadcasting(family, floating, dtype, monkeypatch):
    model = _model(family, "floating" if floating else "standard")
    q, qd = _inputs(model, dtype)
    calls = []
    original = _configuration.direction

    def direction(*args):
        calls.append(True)
        return original(*args)

    monkeypatch.setattr(_configuration, "direction", direction)
    with custom_jvp_mode(True):
        actual = jax.jit(
            lambda q, qd: _products(model.configuration_derivative, q, qd)
        )(q, qd)
        blocks = model._configuration_rate_jacobians(q, qd)
        qb = jnp.stack((q, -q))[:, None]
        vb = jnp.stack((qd, -qd, 2 * qd))[None]
        batched = jax.jit(
            lambda q, qd: jax.jvp(
                model.configuration_derivative, (q, qd), (0.2 * q, -0.1 * qd)
            )
        )(qb, vb)
    expected = jax.jit(
        lambda q, qd: _products(lambda q, qd: _reference(model, q, qd), q, qd)
    )(q, qd)
    _assert_tree(actual, expected, dtype)
    _assert_tree(blocks, expected[4], dtype)
    _assert_tree(
        batched,
        jax.jvp(
            lambda q, qd: _reference(model, q, qd), (qb, vb), (0.2 * qb, -0.1 * vb)
        ),
        dtype,
    )
    assert calls
    assert all(x.dtype == dtype for x in jax.tree.leaves(actual))
    jax.clear_caches()


@pytest.mark.parametrize("floating", [False, True])
def test_planar_rate_uses_identity(floating):
    model = _planar_robot(floating_base=floating)
    q, qd = _inputs(model)
    with custom_jvp_mode(True):
        _assert_tree(
            _products(model.configuration_derivative, q, qd),
            _products(lambda q, qd: qd, q, qd),
        )
        kq, kqd = model._configuration_rate_jacobians(q, qd)
    assert_allclose(kq, 0.0)
    assert_allclose(kqd, jnp.eye(qd.size))
    jax.clear_caches()


@pytest.mark.parametrize("family", ["pcs", "gvs"])
@pytest.mark.parametrize("overridden", [False, True])
def test_parameter_directions_and_override_fallback(family, overridden, monkeypatch):
    model = _model(family, "floating")
    q, qd = _inputs(model)
    if overridden:

        def law(self, q, qd):
            return SoftRobot.configuration_derivative(self, q, qd) + 0.03 * (
                sum(segment.link.density for segment in self.params.segments)
                if family == "gvs"
                else self.params.link.density.sum()
            ) * jnp.sin(q)

        monkeypatch.setattr(type(model), "configuration_derivative", law)

    def fn(scale, q, qd):
        if family == "gvs":
            updated = eqx.tree_at(
                lambda m: tuple(s.link.density for s in m.params.segments),
                model,
                tuple(scale * s.link.density for s in model.params.segments),
            )
        else:
            updated = eqx.tree_at(
                lambda m: m.params.link.density,
                model,
                scale * model.params.link.density,
            )
        return updated.configuration_derivative(q, qd)

    def evaluate(scale, q, qd):
        return (
            jax.jvp(fn, (scale, q, qd), (jnp.array(0.2), 0.1 * q, -0.1 * qd)),
            jax.grad(lambda scale: jnp.sum(fn(scale, q, qd)))(scale),
            model._configuration_rate_jacobians(q, qd),
        )

    with custom_jvp_mode(False):
        expected = jax.jit(evaluate)(jnp.array(1.0), q, qd)
    jax.clear_caches()
    if overridden:

        def forbidden(*args):
            raise AssertionError("An overridden law used the standard matrix blocks")

        monkeypatch.setattr(_configuration, "jacobians", forbidden)
    with custom_jvp_mode(True):
        actual = jax.jit(evaluate)(jnp.array(1.0), q, qd)
    _assert_tree(actual, expected)
    assert (abs(float(actual[1])) > 0) is overridden
    jax.clear_caches()


@pytest.mark.parametrize("family", ["pcs", "gvs"])
def test_disabled_mode_uses_ad(family, monkeypatch):
    model = _model(family, "floating")
    q, qd = _inputs(model)

    def forbidden(*args):
        raise AssertionError(
            "Disabled mode entered analytical configuration derivatives"
        )

    monkeypatch.setattr(_configuration, "direction", forbidden)
    monkeypatch.setattr(_configuration, "jacobians", forbidden)
    with custom_jvp_mode(False):
        _assert_tree(
            _products(model.configuration_derivative, q, qd),
            _products(lambda q, qd: _reference(model, q, qd), q, qd),
        )
        _assert_tree(
            model._configuration_rate_jacobians(q, qd),
            jax.jacfwd(lambda q, qd: _reference(model, q, qd), (0, 1))(q, qd),
        )
    jax.clear_caches()


@pytest.mark.parametrize("family", ["pcs", "gvs"])
@pytest.mark.parametrize("kind", ["standard", "floating", "override"])
def test_full_dynamics_composition(family, kind, monkeypatch):
    model = _model(family, "standard" if kind == "standard" else "floating")
    q, qd = _inputs(model)
    y = model.pack_state(q, qd)
    u = jnp.full(model.num_actuators, 0.02)
    external = jnp.full(model.num_velocities, 0.01)
    if kind == "override":

        def law(self, q, qd):
            return SoftRobot.configuration_derivative(self, q, qd) + 0.1 * jnp.sin(q)

        monkeypatch.setattr(type(model), "configuration_derivative", law)

    def fn(y):
        return model.forward_dynamics(0.0, y, (u, external))

    with custom_jvp_mode(False):
        expected = jax.jit(jax.jacfwd(fn))(y)
    jax.clear_caches()
    calls = []
    original = _configuration.direction

    def direction(*args):
        calls.append(True)
        return original(*args)

    monkeypatch.setattr(_configuration, "direction", direction)
    with custom_jvp_mode(True):
        product = jax.jit(lambda y: jax.jvp(fn, (y,), (0.01 * y,))[1])(y)
        pullback = jax.jit(lambda y: jax.vjp(fn, y)[1](jnp.ones_like(y))[0])(y)
        blocks = model.forward_dynamics_jacobians(0.0, y, (u, external))[0]
        state = model.forward_dynamics_state_jacobian(0.0, y, (u, external))
    for actual, reference in (
        (product, expected @ (0.01 * y)),
        (pullback, expected.T @ jnp.ones_like(y)),
        (blocks, expected),
        (state, expected),
    ):
        assert_allclose(actual, reference, rtol=2e-7, atol=2e-7)
    assert calls
    jax.clear_caches()
