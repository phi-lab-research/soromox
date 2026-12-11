"""Shared component Jacobians must preserve physical force laws and fallbacks."""

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest
from numpy.testing import assert_allclose

from soromox.actuation import ThreadlikeActuator, ThreadlikeImpedance, ThreadlikeRouting
from soromox.actuation.core import Actuator, EffortModel, PassiveElement
from soromox.actuation.friction import ThreadlikeFriction
from soromox.actuation.threadlike._derivatives import path_length_derivatives
from soromox.autodiff import custom_jvp_mode
from soromox.systems import (
    GVS,
    PCS,
    FixedBasisStrainParameterization,
    GVSSegment,
    JointSpec,
    LinkSpec,
    PCSStructure,
)

jax.config.update("jax_enable_x64", True)
pytestmark = pytest.mark.usefixtures("analytical_derivatives")


class NonlinearEffort(EffortModel):
    def effort(self, control, coordinate, velocity):
        return control**2 + 0.2 * coordinate + velocity**2


class NonlinearImpedance(ThreadlikeImpedance):
    def elastic_force(self, robot, q):
        return super().elastic_force(robot, q) + 0.1 * q**3


def _build_model(
    family, kind, segments=2, *, full=False, varying=False, scaled=False, floating=False
):
    """Construct a model with identity, routed, or mixed forces.

    Args:
        family: ``pcs`` or ``gvs``.
        kind: ``identity``, ``threadlike``, ``impedance``, ``mixed``, or ``empty``.
        segments: Number of continuum links.
        full: Whether all six constant strains are active.
        varying: Include varying strain bases and a moving joint for GVS.
        scaled: Whether GVS rotational bases scale with link length.
        floating: Whether to include a spatial floating base.

    Returns:
        Model with nonzero material damping and optional component forces.
    """
    links = [
        LinkSpec.circular(
            length=0.1 + 0.01 * i,
            radius=0.02,
            density=1000.0,
            young_modulus=2e3,
            shear_modulus=1e3,
            material_damping_coefficient=0.01,
            reference_strain=[0.02, -0.01, 0.03, 1.0, 0.01, -0.01],
        )
        for i in range(segments)
    ]
    routing = ThreadlikeRouting.linear(
        intercept=jnp.array([[0.0, 0.01, 0.002], [0.0, -0.012, 0.003]]),
        slope=jnp.array([[0.0, 0.002, -0.001], [0.0, -0.001, 0.002]]),
        start_segment_index=(0, segments - 1),
        end_segment_index=(segments - 1, segments - 1),
    )
    actuator = ThreadlikeActuator.tendons(routing)
    actuator = actuator.update_params(
        transmission=actuator.params.transmission.replace(
            coordinate_scale=jnp.array([-1.0, 0.3])
        )
    )
    actuators = (actuator,)
    passive = ()
    if kind in ("impedance", "mixed"):
        element = ThreadlikeImpedance(
            routing=routing,
            stiffness=jnp.array([10.0, 20.0]),
            damping=jnp.array([0.1, 0.2]),
            rest_length=jnp.array([0.09 * segments, 0.09]),
        )
        passive = (element,)
    if kind == "mixed":
        nonlinear = eqx.tree_at(
            lambda a: a._effort_model,
            ThreadlikeActuator.push_rods(routing),
            NonlinearEffort(),
        )
        friction = ThreadlikeActuator.tendons(
            routing, friction=ThreadlikeFriction.capstan(coefficient=0.2)
        )
        actuators += (nonlinear, friction)
        passive += (
            NonlinearImpedance(
                routing=routing,
                stiffness=jnp.array([3.0, 5.0]),
                damping=jnp.array([0.03, 0.02]),
                rest_length=jnp.array([0.1 * segments, 0.1]),
            ),
        )
    if kind == "identity":
        actuators, passive = None, ()
    elif kind == "empty":
        actuators, passive = (), ()
    if family == "pcs":
        selector = (
            None
            if full
            else jnp.tile(jnp.array([False, False, True, True, False, False]), segments)
        )
        model = PCS.from_links(
            links,
            structure=PCSStructure(num_gauss_points=5, strain_selector=selector),
            backend="jax",
            floating_base=floating,
            actuators=actuators,
            passive_elements=passive,
        )
    else:
        strain_selector = (
            ("kappa_x", "kappa_y", "kappa_z", "sigma_x", "sigma_y", "sigma_z")
            if full
            else ("kappa_z", "sigma_x")
        )
        model = GVS.from_segments(
            [
                GVSSegment(
                    link=link,
                    joint=JointSpec.spherical()
                    if varying and i == 1
                    else JointSpec.fixed(),
                    strain_parameterization=FixedBasisStrainParameterization(
                        family="legendre",
                        components=tuple(
                            component
                            for component, active in zip(
                                (
                                    "kappa_x",
                                    "kappa_y",
                                    "kappa_z",
                                    "sigma_x",
                                    "sigma_y",
                                    "sigma_z",
                                ),
                                strain_selector,
                                strict=True,
                            )
                            if active
                        ),
                        order=tuple(
                            value
                            for value, active in zip(
                                [0, 0, 1 if varying else 0, 0, 0, 0],
                                strain_selector,
                                strict=True,
                            )
                            if active
                        ),
                    ),
                    num_gauss_points=5 + 2 * (i % 2) if varying else 5,
                )
                for i, link in enumerate(links)
            ],
            backend="jax",
            floating_base=floating,
            actuators=actuators,
            passive_elements=passive,
            scale_rotational_basis_by_length=scaled,
        )
    return model


def _inputs(model):
    """Return nonzero state, controls, and external effort."""
    q = jnp.linspace(-0.025, 0.035, model.num_coordinates)
    qd = jnp.linspace(0.04, -0.03, model.num_velocities)
    u = jnp.linspace(0.03, 0.06, model.num_actuators)
    external = jnp.linspace(-0.01, 0.015, qd.size)
    return q, qd, u, external


def assert_tree(actual, expected, rtol=1e-8, atol=1e-9):
    for a, e in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        assert_allclose(a, e, rtol=rtol, atol=atol)


@pytest.mark.parametrize("family", ["pcs", "gvs"])
def test_public_force_jacobians_bypass_component_rules_in_ad_mode(family, monkeypatch):
    model = _build_model(family, "impedance", segments=1)
    q, qd, u, _ = _inputs(model)

    def forbidden(*args, **kwargs):
        raise AssertionError("AD mode called an analytical component rule")

    monkeypatch.setattr(ThreadlikeActuator, "force_jacobians", forbidden)
    monkeypatch.setattr(ThreadlikeImpedance, "force_jacobians", forbidden)
    monkeypatch.setattr(type(model), "_intrinsic_stiffness_and_damping", forbidden)
    with custom_jvp_mode(False):
        expected_actuation = jax.jacfwd(
            lambda q, qd, u: model._actuation_force(q, u, qd), argnums=(0, 1, 2)
        )(q, qd, u)
        expected_passive = jax.jacfwd(model.passive_force, argnums=(0, 1))(q, qd)
        assert_tree(model.actuation_force_jacobians(q, qd, u), expected_actuation)
        assert_tree(model.passive_force_jacobians(q, qd), expected_passive)
    jax.clear_caches()


@pytest.mark.parametrize("family", ["pcs", "gvs"])
@pytest.mark.parametrize("kind", ["identity", "threadlike", "impedance", "mixed"])
def test_component_force_jacobians_match_primal_autodiff(family, kind, monkeypatch):
    model = _build_model(family, kind, varying=family == "gvs", scaled=True)
    q, qd, u, _ = _inputs(model)
    with custom_jvp_mode(False):
        expected = jax.jit(
            jax.jacfwd(
                lambda q, qd, u: (
                    model._actuation_force(q, u, qd) - model.passive_force(q, qd)
                ),
                argnums=(0, 1, 2),
            )
        )(q, qd, u)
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
    actual = jax.jit(lambda q, qd, u: model._applied_force_jacobians(q, qd, u))(
        q, qd, u
    )
    assert_tree(actual, expected)
    assert calls == ([2, 1] if kind == "mixed" else [0, 0])
    jax.clear_caches()


@pytest.mark.parametrize(
    "family,scaled", [("pcs", False), ("gvs", False), ("gvs", True)]
)
def test_fixed_routing_hessians_match_geometry_derivatives(family, scaled):
    model = _build_model(family, "threadlike", varying=family == "gvs", scaled=scaled)
    q, _, _, _ = _inputs(model)
    routing = model.actuators[0].transmission.routing
    length, gradient, hessian = jax.jit(
        lambda q: path_length_derivatives(model, q, routing)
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
    model = _build_model(family, "mixed", segments=1)
    q, qd, u, external = _inputs(model)
    y = model.pack_state(q, qd)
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
    q, qd, u, _ = _inputs(model)
    assert model._intrinsic_stiffness_and_damping() is None
    expected = jax.jacfwd(
        lambda q, qd, u: model._actuation_force(q, u, qd) - model.passive_force(q, qd),
        argnums=(0, 1, 2),
    )(q, qd, u)
    assert_tree(model._applied_force_jacobians(q, qd, u), expected)
    jax.clear_caches()


def test_empty_component_collections():
    model = _build_model("pcs", "empty", segments=1)
    q, qd, u, _ = _inputs(model)
    dq, dqd, du = model._applied_force_jacobians(q, qd, u)
    assert_allclose(dq, -model.K_active)
    assert_allclose(dqd, -model.D_active)
    assert du.shape == (qd.size, 0)


@pytest.mark.parametrize("family", ["pcs", "gvs"])
def test_component_force_jacobians_preserve_float32(family):
    model = _build_model(family, "impedance", segments=1)
    model = jax.tree.map(
        lambda x: x.astype(jnp.float32) if eqx.is_inexact_array(x) else x, model
    )
    q, qd, u, _ = (x.astype(jnp.float32) for x in _inputs(model))
    actual = model._applied_force_jacobians(q, qd, u)
    expected = jax.jacfwd(
        lambda q, qd, u: model._actuation_force(q, u, qd) - model.passive_force(q, qd),
        argnums=(0, 1, 2),
    )(q, qd, u)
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
    q, qd, u, _ = _inputs(model)
    expected = jax.jacfwd(
        lambda q, qd, u: model._actuation_force(q, u, qd), argnums=(0, 1, 2)
    )(q, qd, u)
    assert_tree(model.actuation_force_jacobians(q, qd, u), expected)
    assert_tree(model.actuation_force_derivative_u(q, u, qd), expected[2])
    jax.clear_caches()


def test_collapsed_path_preserves_safe_normalization():
    model = _build_model("pcs", "threadlike", segments=1, full=True)
    routing = model.actuators[0].transmission.routing
    routing = routing.update_params(slope=jnp.zeros_like(routing.params.slope))
    q = -model.xi_ref
    _, gradient, hessian = path_length_derivatives(model, q, routing)
    assert_allclose(gradient, 0)
    assert_allclose(hessian, 0)
    expected = jax.jacfwd(lambda q: routing.path_velocity_jacobian(model, q))(q)
    assert_tree(hessian, expected)
    jax.clear_caches()


@pytest.mark.parametrize("family", ["pcs", "gvs"])
@pytest.mark.parametrize("moving", [False, True])
def test_euclidean_force_jacobians(family, moving, monkeypatch):
    from soromox.actuation import RoutingSpanParams, StraightSpanRouting

    model = _build_model(family, "empty", varying=moving and family == "gvs")
    # Two spans of one path include the connection between their joint guides.
    starts = jnp.array([[0.0, 0.01, 0.003], [0.0, -0.008, 0.004]])
    ends = jnp.array([[0.0, 0.012, -0.002], [0.0, -0.009, 0.005]])
    routing = StraightSpanRouting(
        RoutingSpanParams(starts, ends, (0, 0), (0, 1), (0, 1))
    )
    actuator = ThreadlikeActuator.tendons(routing)
    passive = ThreadlikeImpedance(
        routing=routing,
        stiffness=jnp.array([4.0]),
        damping=jnp.array([0.03]),
        rest_length=jnp.array([0.2]),
    )
    model = type(model)(
        model.params,
        model.structure
        if family == "gvs"
        else PCSStructure(
            num_gauss_points=5,
            strain_selector=jnp.tile(
                jnp.array([False, False, True, True, False, False]), 2
            ),
        ),
        floating_base=moving,
        actuators=(actuator,),
        passive_elements=(passive,),
        backend="jax",
    )
    q, qd, u, external = _inputs(model)
    if moving:
        q = q.at[:4].set(jnp.array([0.1, -0.2, 0.15, 1.1]))

    def lengths(q):
        return routing.solve_routing(model, q, backend="jax").path_lengths

    with custom_jvp_mode(False):
        expected_geometry = (
            lengths(q),
            jax.jacfwd(lengths)(q),
            jax.jacfwd(jax.jacfwd(lengths))(q),
        )
        expected = jax.jacfwd(
            lambda q, qd, u: (
                model._actuation_force(q, u, qd) - model.passive_force(q, qd)
            ),
            argnums=(0, 1, 2),
        )(q, qd, u)
        y = model.pack_state(q, qd)
        expected_dynamics = jax.jit(
            jax.jacfwd(lambda y: model._forward_dynamics(0.0, y, (u, external)))
        )(y)

    def forbidden(*args, **kwargs):
        raise AssertionError("Euclidean routing used component AD")

    monkeypatch.setattr(Actuator, "force_jacobians", forbidden)
    monkeypatch.setattr(PassiveElement, "force_jacobians", forbidden)
    assert_tree(
        jax.jit(lambda q: routing.path_length_derivatives(model, q))(q),
        expected_geometry,
        rtol=2e-6,
        atol=1e-8,
    )
    assert_tree(
        model._applied_force_jacobians(q, qd, u), expected, rtol=2e-6, atol=1e-8
    )
    assert_tree(
        model.forward_dynamics_state_jacobian(0.0, y, (u, external)),
        expected_dynamics,
        rtol=3e-6,
        atol=2e-7,
    )
    _assert_dynamics_directions(model, q, qd, u, external)
    jax.clear_caches()


def test_euclidean_distance_degeneracies():
    from soromox.actuation.threadlike.straight_span import (
        _distance_derivatives,
    )

    kinematics = (jnp.eye(4), jnp.zeros((6, 2)), jnp.zeros((6, 2, 2)))
    offset = jnp.zeros(3)
    length, gradient, hessian = _distance_derivatives(kinematics, offset, offset, True)
    assert_allclose(length, 0.0)
    assert_allclose(gradient, 0.0)
    assert_allclose(hessian, 0.0)
    length, gradient, hessian = _distance_derivatives(kinematics, offset, offset, False)
    assert_allclose(length, 0.0)
    assert jnp.all(jnp.isnan(gradient))
    assert jnp.all(jnp.isnan(hessian))


def _assert_dynamics_directions(model, q, qd, u, external):
    """Compare forward/inverse products and pullbacks against the primal AD laws."""
    y = model.pack_state(q, qd)
    acceleration = jnp.linspace(0.01, 0.03, qd.size)

    def evaluate(y, u, external, acceleration):
        def forward(y, u, f):
            return model.forward_dynamics(0.0, y, (u, f))

        inputs = (y, u, external)
        directions = tuple(jnp.linspace(-0.01, 0.02, x.size) for x in inputs)
        forward_jvp = jax.jvp(forward, inputs, directions)
        forward_vjp = jax.vjp(forward, *inputs)[1](jnp.linspace(0.01, 0.02, y.size))
        # Control-only directions must use the component input block as well.
        control = jax.jvp(lambda u: forward(y, u, external), (u,), (directions[1],))[1]
        position, velocity, _ = model.split_state(y)
        inverse = model.inverse_dynamics
        inverse_inputs = (position, velocity, acceleration)
        inverse_directions = tuple(jnp.full_like(x, 0.01) for x in inverse_inputs)
        inverse_jvp = jax.jvp(inverse, inverse_inputs, inverse_directions)
        inverse_vjp = jax.vjp(inverse, *inverse_inputs)[1](
            jnp.full_like(velocity, 0.02)
        )
        velocity_only = jax.jvp(
            lambda qd: inverse(position, qd, acceleration),
            (velocity,),
            (inverse_directions[1],),
        )[1]
        return (
            forward_jvp,
            forward_vjp,
            control,
            inverse_jvp,
            inverse_vjp,
            velocity_only,
        )

    with custom_jvp_mode(False):
        expected = jax.jit(evaluate)(y, u, external, acceleration)
    # The derivative mode is captured at trace time; retrace the same callable.
    jax.clear_caches()
    with custom_jvp_mode(True):
        actual = jax.jit(evaluate)(y, u, external, acceleration)
    assert_tree(actual, expected, rtol=3e-6, atol=2e-7)


@pytest.mark.parametrize("family", ["pcs", "gvs"])
@pytest.mark.parametrize("floating", [False, True])
@pytest.mark.parametrize("kind", ["impedance", "mixed"])
def test_directional_dynamics_share_component_dispatch(
    family, floating, kind, monkeypatch
):
    model = _build_model(family, kind, segments=1, floating=floating)
    q, qd, u, external = _inputs(model)
    if floating:
        q = q.at[:4].set(jnp.array([0.1, -0.2, 0.15, 1.1]))
    from soromox.systems import SoftRobot

    calls = [0, 0]
    actuator_blocks = SoftRobot.actuation_force_jacobians
    passive_blocks = SoftRobot.passive_force_jacobians
    actuator_ad, passive_ad = Actuator.force_jacobians, PassiveElement.force_jacobians

    def actuation(*args):
        calls[0] += 1
        return actuator_blocks(*args)

    def passive(*args):
        calls[1] += 1
        return passive_blocks(*args)

    def fallback_actuator(component, *args):
        assert kind == "mixed"
        assert (
            isinstance(component.effort_model, NonlinearEffort)
            or not component.transmission.friction.is_frictionless
        )
        return actuator_ad(component, *args)

    def fallback_passive(component, *args):
        assert kind == "mixed" and isinstance(component, NonlinearImpedance)
        return passive_ad(component, *args)

    monkeypatch.setattr(SoftRobot, "actuation_force_jacobians", actuation)
    monkeypatch.setattr(SoftRobot, "passive_force_jacobians", passive)
    monkeypatch.setattr(Actuator, "force_jacobians", fallback_actuator)
    monkeypatch.setattr(PassiveElement, "force_jacobians", fallback_passive)
    _assert_dynamics_directions(model, q, qd, u, external)
    assert all(calls)
    jax.clear_caches()
