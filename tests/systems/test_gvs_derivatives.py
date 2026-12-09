"""Analytical GVS dynamics must agree with independent primal differentiation."""

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest
from numpy.testing import assert_allclose

from soromox import custom_jvp_mode
from soromox.actuation import ThreadlikeActuator, ThreadlikeImpedance, ThreadlikeRouting
from soromox.systems import (
    GVS,
    PCS,
    GVSSegment,
    JointSpec,
    LinearProfile,
    LinkSpec,
    PCSStructure,
    SoftRobot,
    StrainBasisSpec,
    _dynamics,
)
from soromox.systems.components.inertia import spatial_inertia

jax.config.update("jax_enable_x64", True)


def _model(kind="variable", *, scaled=False, fixed_joint=False):
    """Construct the GVS model used by derivative regression checks.

    Args:
        kind: Model variant selecting joint, basis, inertia, or actuation features.
        scaled: Whether rotational basis values are scaled by segment length.
        fixed_joint: Whether to use a fixed root joint, avoiding redundant floating-base
            DOFs.

    Returns:
        Configured GVS model for the requested test variant.
    """
    segments = [
        GVSSegment(
            link=LinkSpec.circular(
                length=0.2,
                radius=LinearProfile(0.02, 0.016),
                density=1000.0,
                young_modulus=2e3,
                shear_modulus=1e3,
                material_damping_coefficient=0.01,
                reference_strain=[0.1, -0.05, 0.03, 1.0, 0.02, 0.0],
            ),
            joint=JointSpec(type="fixed") if fixed_joint else JointSpec.spherical(),
            basis=StrainBasisSpec(
                type="legendre",
                strain_selector=("kappa_y", "kappa_z", "sigma_x"),
                basis_order=[0, 1, 1, 0, 0, 0],
            ),
            num_gauss_points=5,
        )
    ]
    if kind == "heterogeneous":
        segments.append(
            GVSSegment(
                link=LinkSpec.rectangular(
                    length=0.13,
                    height=0.025,
                    width=0.018,
                    density=950.0,
                    young_modulus=2e3,
                    shear_modulus=1e3,
                    material_damping_coefficient=0.02,
                    reference_strain=[0.0, 0.1, 0.0, 1.0, 0.0, 0.0],
                ),
                joint=JointSpec.prismatic(axis="x"),
                basis=StrainBasisSpec(
                    type="monomial",
                    strain_selector=("kappa_x", "sigma_y"),
                    basis_order=1,
                ),
                num_gauss_points=6,
            )
        )
    components = {}
    if kind == "threadlike":
        routing = ThreadlikeRouting.linear(
            intercept=jnp.array([[0.0, 0.01, 0.0], [0.0, -0.01, 0.0]]),
            slope=jnp.zeros((2, 3)),
            start_segment_index=(0, 0),
            end_segment_index=(0, 0),
        )
        components = {
            "actuators": ThreadlikeActuator.tendons(routing),
            "passive_elements": (
                ThreadlikeImpedance(
                    routing=routing,
                    stiffness=jnp.array([10.0, 20.0]),
                    damping=jnp.array([0.1, 0.2]),
                    rest_length=jnp.array([0.19, 0.2]),
                ),
            ),
        }
    model = GVS.from_segments(
        segments,
        backend="jax",
        scale_rotational_basis_by_length=scaled,
        floating_base=kind == "floating",
        gravity=jnp.array([1.2, -2.0, -9.5]),
        base_pose=jnp.array([0.0, 0.0, 0.2, jnp.sqrt(0.96), 0.2, 0.0, 0.0]),
        **components,
    )
    if kind == "inertia":
        sectional = spatial_inertia(
            jnp.array(1.1), jnp.array([0.0, 0.003, -0.002]), 0.002 * jnp.eye(3)
        )
        model = model.update_link_params(
            sectional_inertia=sectional[None], tip_inertia=0.01 * jnp.eye(6)[None]
        )
    return model


def _inputs(model):
    q = jnp.linspace(-0.025, 0.035, model.num_coordinates)
    if model.floating_base:
        q = q.at[:4].set(jnp.array([0.0, 0.0, 0.0, 1.0]))
    qd = jnp.linspace(0.04, -0.03, model.num_velocities)
    dq = jnp.linspace(-0.12, 0.15, q.size)
    dqd = jnp.linspace(0.05, -0.1, qd.size)
    return q, qd, dq, dqd


def _assert_tree(actual, expected, *, rtol=2e-7, atol=2e-9):
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        assert_allclose(a, b, rtol=rtol, atol=atol)


@pytest.mark.parametrize("kind", ["variable", "heterogeneous", "inertia"])
@pytest.mark.parametrize("scaled", [False, True])
def test_terms_state_pushforward_matches_autodiff_and_finite_difference(kind, scaled):
    model = _model(kind, scaled=scaled)
    q, qd, dq, dqd = _inputs(model)
    eps = 1e-5
    for position in (jnp.zeros_like(q), q):
        actual = model._dynamics_terms_with_state_pushforward(position, qd, dq, dqd)
        values, directions = jax.jvp(
            model._assemble_dynamics_terms, (position, qd), (dq, dqd)
        )
        _assert_tree(actual, (*values, *directions))
        plus = model._assemble_dynamics_terms(position + eps * dq, qd + eps * dqd)
        minus = model._assemble_dynamics_terms(position - eps * dq, qd - eps * dqd)
        _assert_tree(
            actual[3:],
            jax.tree.map(lambda p, m: (p - m) / (2 * eps), plus, minus),
            rtol=2e-5,
            atol=2e-8,
        )
    jax.clear_caches()


@pytest.mark.parametrize("kind", ["variable", "heterogeneous", "inertia"])
def test_inertial_force_jacobians_and_direction_columns(kind):
    model = _model(kind)
    q, qd, dq, dqd = _inputs(model)
    qdd = jnp.linspace(-0.03, 0.02, qd.size)

    def effort(q, qd, a):
        mass, bias, gravity = model._assemble_dynamics_terms(q, qd)
        return mass @ a + bias + gravity

    expected = jax.jacfwd(effort, argnums=(0, 1, 2))(q, qd, qdd)
    _assert_tree(model._inertial_force_jacobians(q, qd, qdd), expected[:2])
    assert_allclose(model.inertia_matrix(q), expected[2], rtol=1e-9, atol=1e-11)
    q_seeds = jnp.stack((dq, q), axis=1)
    v_seeds = jnp.stack((dqd, qd), axis=1)
    _assert_tree(
        model._inertial_force_state_pushforward(q, qd, qdd, q_seeds, v_seeds),
        expected[0] @ q_seeds + expected[1] @ v_seeds,
    )
    jax.clear_caches()


def test_explicit_inertial_jacobian_does_not_use_directional_sweeps(monkeypatch):
    model = _model("heterogeneous", scaled=True)
    q, qd, _, _ = _inputs(model)
    acceleration = jnp.linspace(-0.03, 0.04, qd.size)
    jax.clear_caches()

    def forbidden(*args, **kwargs):
        raise AssertionError("Explicit Jacobians must assemble derivative blocks")

    monkeypatch.setattr(GVS, "_recursive_dynamics_state_pushforward", forbidden)
    monkeypatch.setattr(GVS, "_inertial_force_state_pushforward", forbidden)
    monkeypatch.setattr(SoftRobot, "_inertial_force_jacobians", forbidden)
    actual = model._inertial_force_jacobians(q, qd, acceleration)

    def effort(position, velocity):
        mass, bias, gravity = model._assemble_dynamics_terms(position, velocity)
        return mass @ acceleration + bias + gravity

    _assert_tree(actual, jax.jacfwd(effort, argnums=(0, 1))(q, qd))
    jax.clear_caches()


@pytest.mark.usefixtures("analytical_derivatives")
@pytest.mark.parametrize("kind", ["variable", "threadlike"])
def test_forward_dynamics_jacobians_include_inputs_and_passive_forces(kind):
    model = _model(kind)
    q, qd, _, _ = _inputs(model)
    y = model.pack_state(q, qd)
    u = jnp.linspace(0.03, 0.05, model.num_actuators)
    force = jnp.linspace(-0.01, 0.015, qd.size)

    def reference(state, control, external):
        return model._forward_dynamics(0.0, state, (control, external))

    expected = jax.jacfwd(reference, argnums=(0, 1, 2))(y, u, force)
    _assert_tree(model.forward_dynamics_jacobians(0.0, y, (u, force)), expected)
    _assert_tree(model.forward_dynamics_state_jacobian(0.0, y, (u, force)), expected[0])
    _assert_tree(
        model.forward_dynamics_input_derivatives(q, u, qd),
        (expected[1][q.size :], expected[2][q.size :]),
    )
    qdd = reference(y, u, force)[q.size :]
    _assert_tree(
        model.forward_dynamics_derivatives(q, qd, qdd, u),
        (expected[0][q.size :, : q.size], expected[0][q.size :, q.size :]),
    )
    jax.clear_caches()


@pytest.mark.usefixtures("analytical_derivatives")
@pytest.mark.parametrize("operation", ["terms", "forward", "inverse"])
def test_custom_state_jvp_and_vjp_use_the_recurrence(operation, monkeypatch):
    model = _model()
    q, qd, dq, dqd = _inputs(model)
    y, dy = model.pack_state(q, qd), jnp.concatenate((dq, dqd))
    u = jnp.full((model.num_actuators,), 0.02)
    force = jnp.full_like(qd, 0.01)
    if operation == "terms":
        point, direction = y, dy

        def public(state):
            return model.dynamics_terms(*jnp.split(state, 2))

        def raw(state):
            return model._assemble_dynamics_terms(*jnp.split(state, 2))
    elif operation == "forward":
        point, direction = y, dy

        def public(state):
            return model.forward_dynamics(0.0, state, (u, force))

        def raw(state):
            return model._forward_dynamics(0.0, state, (u, force))
    else:
        point, direction = y, dy

        def public(state):
            return model.inverse_dynamics(*jnp.split(state, 2), qd)

        def raw(state):
            return model._inverse_dynamics(*jnp.split(state, 2), qd)

    expected = jax.jvp(raw, (point,), (direction,))
    cotangent = jax.tree.map(jnp.ones_like, expected[0])
    expected_reverse = jax.vjp(raw, point)[1](cotangent)

    def forbidden(*args, **kwargs):
        raise AssertionError("State derivatives must use the analytical recurrence")

    monkeypatch.setattr(_dynamics, "ad_terms_jvp", forbidden)
    if operation != "terms":
        # Dynamics state products must contract acceleration directly, rather
        # than constructing mass-matrix derivatives as an intermediate.
        monkeypatch.setattr(GVS, "_dynamics_terms_with_state_pushforward", forbidden)
    if operation == "inverse":
        monkeypatch.setattr(GVS, "_assemble_dynamics_terms", forbidden)
    _assert_tree(
        jax.jit(lambda x, d: jax.jvp(public, (x,), (d,)))(point, direction), expected
    )
    _assert_tree(jax.vjp(public, point)[1](cotangent), expected_reverse)
    jax.clear_caches()


@pytest.mark.usefixtures("analytical_derivatives")
def test_model_parameter_and_floating_state_directions_match_autodiff(monkeypatch):
    model = _model()
    q, qd, dq, dqd = _inputs(model)
    rho = model.params.link.density

    def parameterized(density, position, velocity, public):
        updated = model.update_link_params(density=density)
        fn = updated.dynamics_terms if public else updated._assemble_dynamics_terms
        return fn(position, velocity)

    primals, tangents = (rho, q, qd), (0.01 * rho, dq, dqd)
    _assert_tree(
        jax.jvp(lambda *x: parameterized(*x, True), primals, tangents),
        jax.jvp(lambda *x: parameterized(*x, False), primals, tangents),
    )
    floating = _model("floating")
    assert floating._supports_analytical_inertia()

    def forbidden(*args, **kwargs):
        raise AssertionError("Floating state directions used the inertia AD fallback")

    monkeypatch.setattr(_dynamics, "ad_terms_jvp", forbidden)
    q, qd, dq, dqd = _inputs(floating)
    _assert_tree(
        jax.jvp(floating.dynamics_terms, (q, qd), (dq, dqd)),
        jax.jvp(floating._assemble_dynamics_terms, (q, qd), (dq, dqd)),
    )
    jax.clear_caches()


def test_default_mode_optional_inputs_and_float32():
    """Check default differentiation, optional inputs, and float32 accuracy.

    Args:
        None.

    Returns:
        None; assertions verify derivatives and expected input errors.
    """
    model = _model()
    q, qd, dq, dqd = _inputs(model)
    y = model.pack_state(q, qd)
    with custom_jvp_mode(False):
        _assert_tree(
            jax.jvp(model.dynamics_terms, (q, qd), (dq, dqd)),
            jax.jvp(model._assemble_dynamics_terms, (q, qd), (dq, dqd)),
        )
    reference = jax.jacfwd(lambda state: model._forward_dynamics(0.0, state))(y)
    _assert_tree(model.forward_dynamics_state_jacobian(0.0, y), reference)
    with pytest.raises(ValueError, match="length 1 or 2"):
        model.forward_dynamics_jacobians(0.0, y, ())
    single = jax.tree.map(
        lambda value: (
            value.astype(jnp.float32) if eqx.is_inexact_array(value) else value
        ),
        model,
    )
    # Compare full float32 arithmetic with the float64 reference on every device.
    with jax.default_matmul_precision("highest"):
        actual = single._dynamics_terms_with_state_pushforward(
            *(x.astype(jnp.float32) for x in (q, qd, dq, dqd))
        )
        expected = model._dynamics_terms_with_state_pushforward(q, qd, dq, dqd)
    for value in actual:
        assert value.dtype == jnp.float32
    _assert_tree(actual, expected, rtol=2e-4, atol=2e-6)
    jax.clear_caches()


def test_constant_basis_state_derivatives_match_pcs():
    link = LinkSpec.circular(
        length=0.2,
        radius=0.02,
        density=1000.0,
        young_modulus=2e3,
        shear_modulus=1e3,
        reference_strain=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
    )
    variable = GVS.from_segments(
        [
            GVSSegment(
                link=link,
                joint=JointSpec.fixed(),
                basis=StrainBasisSpec(
                    type="monomial", strain_selector=[1, 1, 1, 1, 1, 1], basis_order=0
                ),
                num_gauss_points=5,
            )
        ],
        backend="jax",
    )
    constant = PCS.from_links(
        [link], structure=PCSStructure(num_gauss_points=5), backend="jax"
    )
    arguments = _inputs(variable)
    _assert_tree(
        variable._dynamics_terms_with_state_pushforward(*arguments),
        constant._dynamics_terms_with_state_pushforward(*arguments),
        rtol=1e-8,
        atol=1e-10,
    )
    jax.clear_caches()


@pytest.mark.usefixtures("analytical_derivatives")
def test_state_rules_support_second_derivatives():
    model = _model()
    q, qd, dq, dqd = _inputs(model)
    y = model.pack_state(q, qd)
    direction = jnp.concatenate((dq, dqd))

    def loss(state, public):
        position, velocity = jnp.split(state, 2)
        fn = model.dynamics_terms if public else model._assemble_dynamics_terms
        mass, bias, gravity = fn(position, velocity)
        return jnp.sum(mass) + 0.01 * jnp.sum(bias) + 0.1 * jnp.sum(gravity)

    def hessian_product(public):
        gradient = jax.grad(lambda state: loss(state, public))
        return jax.jit(lambda state, seed: jax.jvp(gradient, (state,), (seed,))[1])(
            y, direction
        )

    _assert_tree(hessian_product(True), hessian_product(False), rtol=2e-6, atol=2e-8)
    jax.clear_caches()


@pytest.mark.parametrize("kind", ["variable", "heterogeneous", "floating", "inertia"])
def test_recursive_mass_action_and_articulated_solve(kind):
    """Check spatial inertia actions and solves across supported model layouts.

    Args:
        kind: Parametrized variable-basis, heterogeneous, floating, or full-inertia
            layout.

    Returns:
        None; assertions compare physical mass actions and recovered accelerations.
    """
    from soromox.systems.gvs import _dynamics as spatial

    # A massless spherical root joint plus a floating base has redundant DOFs.
    model = _model(kind, fixed_joint=kind == "floating")
    q, qd, _, _ = _inputs(model)
    acceleration = jnp.linspace(-0.3, 0.4, model.num_velocities)
    nodes, initial, _ = spatial._prepare(model, q, qd)
    mass, _, _ = spatial._assemble_prepared(model, nodes, initial)
    action = spatial.inertia_action(model, nodes, initial[0], acceleration)
    assert_allclose(action, mass @ acceleration, rtol=2e-12, atol=2e-12)
    solve = spatial.prepare_inertia_solver(model, q, mass)
    assert_allclose(solve(action), acceleration, rtol=2e-9, atol=2e-9)
    columns = jnp.stack((action, -2 * action), axis=1)
    assert_allclose(
        jax.vmap(solve, in_axes=1, out_axes=1)(columns),
        jnp.stack((acceleration, -2 * acceleration), axis=1),
        rtol=2e-9,
        atol=2e-9,
    )
    jax.clear_caches()


@pytest.mark.skipif(jax.default_backend() != "cpu", reason="CPU articulated solve")
def test_long_gvs_jacobians_against_extended_precision_reference():
    """Check all mode/direction combinations and independent reference entries for a long rod.

    Args:
        None.

    Returns:
        None; assertions use the benchmark tolerance and extended-precision reference
        values.
    """
    from soromox.systems.components import (
        RodConstitutiveLaw,
        TorsionRodModel,
        TransverseShearRodModel,
    )

    segment = GVSSegment(
        link=LinkSpec.circular(
            constitutive_law=RodConstitutiveLaw(
                transverse_shear=TransverseShearRodModel.UNIFORM,
                torsion=TorsionRodModel.POLAR_MOMENT,
            ),
            young_modulus=1e6,
            shear_modulus=1e6 / 2.9,
            density=980.0,
            material_damping_coefficient=2.5e3,
            length=0.25,
            radius=0.02,
            reference_strain=[0, 0, 0, 1, 0, 0],
        ),
        joint=JointSpec(type="fixed"),
        basis=StrainBasisSpec(type="legendre", strain_selector=[1] * 6, basis_order=0),
        num_gauss_points=5,
    )
    model = GVS.from_segments(
        [segment] * 32, gravity=jnp.array([0.0, 0.0, 9.81]), backend="jax"
    )
    keys = jax.random.split(jax.random.PRNGKey(0), 4)
    q = 1e-3 * jax.random.normal(keys[0], (model.num_coordinates,))
    qd = 1e-3 * jax.random.normal(keys[1], (model.num_velocities,))
    state = model.pack_state(q, qd)
    control = jnp.zeros(model.num_actuators)
    rows = jnp.array([206, 199, 200, 199, 198, 234, 235])
    columns = jnp.array([88, 71, 82, 14, 37, 61, 8])
    reference = jnp.array(
        [
            4.041654678941109607,
            48.754412317687523017,
            4.5070921906596491022,
            -0.49937699057786431582,
            -0.544687026555876071,
            -32.851369825660952456,
            7.0778314178446678943e-5,
        ]
    )
    jacobians = []
    for enabled in (False, True):
        with custom_jvp_mode(enabled):

            def dynamics(value):
                """Evaluate forward dynamics with the captured fixed control.

                Args:
                    value: Packed configuration and velocity.

                Returns:
                    Packed state derivative with the same shape as value.
                """
                return model.forward_dynamics(0.0, value, (control,))

            for transform in (jax.jacfwd, jax.jacrev):
                jacobian = jax.jit(transform(dynamics))(state)
                assert_allclose(
                    jacobian[rows, columns], reference, rtol=1e-7, atol=2e-5
                )
                jacobians.append(jacobian)
    for jacobian in jacobians[1:]:
        assert_allclose(jacobian, jacobians[0], rtol=1e-7, atol=2e-5)
    jax.clear_caches()
