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
    FixedBasisStrainParameterization,
    GVSSegment,
    JointSpec,
    LinkSpec,
    PCSStructure,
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
                strain_selector=jnp.zeros(6, dtype=bool)
                if kind == "rigid"
                else jnp.array([False, False, True, True, False, False]),
            ),
            floating_base=kind in ("floating", "rigid"),
            backend="jax",
        )
    else:
        robot = GVS.from_segments(
            [
                GVSSegment(
                    link=link,
                    joint=JointSpec.fixed(),
                    strain_parameterization=FixedBasisStrainParameterization(
                        family="legendre",
                        components=() if kind == "rigid" else ("kappa_z", "sigma_x"),
                        order=0,
                    ),
                    num_gauss_points=5,
                )
            ],
            max_dof=1 if kind == "rigid" else None,
            floating_base=kind in ("floating", "rigid"),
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
    qd = jnp.full(model.num_velocities, 0.01)
    u = jnp.full(model.num_actuators, 0.03)
    external = jnp.full(model.num_velocities, 0.01)
    y = model.pack_state(q, qd)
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


def _floating_model(family, custom):
    links = [
        LinkSpec.circular(
            length=length,
            radius=0.02,
            density=1000.0,
            young_modulus=2e3,
            shear_modulus=1e3,
            reference_strain=[0.02, -0.01, 0.03, 1.0, 0.01, 0.0],
        )
        for length in (0.13, 0.09)
    ]
    if family == "pcs":
        model = PCS.from_links(
            links,
            structure=PCSStructure(
                num_gauss_points=5,
                strain_selector=jnp.array(
                    [
                        False,
                        True,
                        True,
                        True,
                        False,
                        False,
                        False,
                        False,
                        True,
                        True,
                        False,
                        False,
                    ]
                ),
            ),
            floating_base=True,
            backend="jax",
        )
    else:
        model = GVS.from_segments(
            [
                GVSSegment(
                    link=link,
                    joint=JointSpec.fixed() if i == 0 else JointSpec.spherical(),
                    strain_parameterization=FixedBasisStrainParameterization(
                        family="legendre",
                        components=("kappa_z", "sigma_x"),
                        order=(
                            1,
                            0,
                        ),
                    ),
                    num_gauss_points=5 + i,
                )
                for i, link in enumerate(links)
            ],
            floating_base=True,
            backend="jax",
            scale_rotational_basis_by_length=True,
        )
    if custom:
        from soromox.systems.components.inertia import spatial_inertia

        sectional = spatial_inertia(
            jnp.array(1.2), jnp.array([0.01, -0.003, 0.004]), 0.002 * jnp.eye(3)
        )
        tip = spatial_inertia(
            jnp.array(0.03), jnp.array([0.002, 0.004, 0.01]), 0.0001 * jnp.eye(3)
        )
        model = model.update_link_params(
            sectional_inertia=jnp.stack((sectional, 1.1 * sectional)),
            tip_inertia=jnp.stack((tip, 1.3 * tip)),
        )
    return model


@pytest.mark.parametrize("family", ["pcs", "gvs"])
@pytest.mark.parametrize("custom", [False, True])
def test_floating_inertia_blocks_directions_and_dynamics(family, custom, monkeypatch):
    from soromox.systems import SoftRobot

    model = _floating_model(family, custom)
    q = (
        jnp.linspace(-0.04, 0.06, model.num_coordinates)
        .at[:4]
        .set(jnp.array([0.2, -0.3, 0.15, -1.1]))
    )
    qd = jnp.linspace(-0.11, 0.08, model.num_velocities)
    a = jnp.linspace(0.04, -0.03, qd.size)
    dq = jnp.sin(jnp.arange(q.size * 3).reshape(q.size, 3)) * 0.02
    dqd = jnp.cos(jnp.arange(qd.size * 3).reshape(qd.size, 3)) * 0.03
    u = jnp.linspace(0.01, 0.03, model.num_actuators)
    state = model.pack_state(q, qd)
    direction = model.pack_state(dq[:, 0], dqd[:, 0])

    def effort(q, qd):
        m, c, g = model._assemble_dynamics_terms(q, qd)
        return m @ a + c + g

    with custom_jvp_mode(False):
        expected = jax.jit(jax.jacfwd(effort, argnums=(0, 1)))(q, qd)
        terms, dterms = jax.jit(
            lambda q, qd, dq, dqd: jax.jvp(
                model._assemble_dynamics_terms, (q, qd), (dq, dqd)
            )
        )(q, qd, dq[:, 0], dqd[:, 0])
        full = jax.jit(
            jax.jacfwd(
                lambda y, u, e: model._forward_dynamics(0.0, y, (u, e)),
                argnums=(0, 1, 2),
            )
        )(state, u, a)

    def forbidden(*args, **kwargs):
        raise AssertionError("Analytical inertia requested a primal AD fallback")

    monkeypatch.setattr(SoftRobot, "_inertial_force_jacobians", forbidden)
    with monkeypatch.context() as m:
        m.setattr(type(model), "_assemble_dynamics_terms", forbidden)
        actual = model._inertial_force_jacobians(q, qd, a)
        actions = model._inertial_force_state_pushforward(q, qd, a, dq, dqd)
    for result, reference in zip(actual, expected, strict=True):
        assert_allclose(result, reference, rtol=2e-7, atol=1e-8, equal_nan=False)
    assert_allclose(
        actions,
        expected[0] @ dq + expected[1] @ dqd,
        rtol=2e-7,
        atol=1e-8,
        equal_nan=False,
    )
    actual_terms = model._dynamics_terms_with_state_pushforward(
        q, qd, dq[:, 0], dqd[:, 0]
    )
    for result, reference in zip(actual_terms, (*terms, *dterms), strict=True):
        assert_allclose(result, reference, rtol=2e-7, atol=1e-8, equal_nan=False)
    with custom_jvp_mode(True):
        actual_full = model.forward_dynamics_jacobians(0.0, state, (u, a))
        action = jax.jit(
            lambda y, d: jax.jvp(
                lambda y: model.forward_dynamics(0.0, y, (u, a)), (y,), (d,)
            )[1]
        )(state, direction)
        transpose = jax.jit(
            jax.grad(lambda y: jnp.sum(model.forward_dynamics(0.0, y, (u, a))))
        )(state)
    for result, reference in zip(actual_full, full, strict=True):
        assert_allclose(result, reference, rtol=3e-6, atol=2e-6, equal_nan=False)
    assert_allclose(action, full[0] @ direction, rtol=3e-6, atol=2e-6, equal_nan=False)
    assert_allclose(
        transpose, full[0].sum(axis=0), rtol=3e-6, atol=2e-6, equal_nan=False
    )
    jax.clear_caches()


@pytest.mark.parametrize(
    "quaternion", [(0.0, 0.0, 0.0, 1.0), (1.2, 0.0, 0.0, 0.0), (0.2, -0.3, 0.1, -1.1)]
)
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_root_motion_directions_include_quaternion_normalization(quaternion, dtype):
    import equinox as eqx

    from soromox.systems._inertia_derivatives import root_state

    model = jax.tree.map(
        lambda x: x.astype(dtype) if eqx.is_inexact_array(x) else x,
        _model("pcs", "floating"),
    )
    q = (
        jnp.zeros(model.num_coordinates, dtype=dtype)
        .at[:4]
        .set(jnp.array(quaternion, dtype=dtype))
    )
    qd = jnp.linspace(-0.3, 0.2, model.num_velocities, dtype=dtype)
    a = -0.2 * qd
    dq = jnp.linspace(0.1, -0.1, q.size, dtype=dtype)
    dqd = 0.3 * qd

    def motion(q, qd):
        base, bias, velocity, gravity = model._floating_base_body_kinematics(q, qd)
        return jnp.concatenate((velocity, base @ a[:6] + bias, gravity))

    expected, direction = jax.jvp(motion, (q, qd), (dq, dqd))
    state, _, _ = root_state(model, q, qd, a, dq[:, None], dqd[:, None])
    tol = 2e-6 if dtype == jnp.float32 else 1e-12
    assert_allclose(
        jnp.concatenate(state[:3]), expected, rtol=tol, atol=tol, equal_nan=False
    )
    assert_allclose(
        jnp.concatenate(state[3:])[:, 0], direction, rtol=tol, atol=tol, equal_nan=False
    )
    assert all(x.dtype == dtype for x in state)
    radial = jnp.zeros_like(q).at[:4].set(q[:4])
    state, _, rotation = root_state(
        model, q, qd, a, radial[:, None], jnp.zeros_like(dqd[:, None])
    )
    assert_allclose(rotation, 0.0, atol=tol)
    assert_allclose(jnp.concatenate(state[3:]), 0.0, atol=tol)


@pytest.mark.parametrize("family", ["pcs", "gvs"])
def test_rigid_floating_body_has_analytical_base_jacobians(family):
    model = _model(family, "rigid")
    assert model.num_internal_dofs == 0
    q = jnp.array([0.1, -0.2, 0.3, 0.9, 0.02, 0.01, -0.03])
    qd = jnp.linspace(-0.1, 0.2, 6)
    a = -0.1 * qd
    dq = jnp.linspace(0.02, -0.03, 7)
    dqd = 0.2 * qd

    def effort(q, qd):
        m, c, g = model._assemble_dynamics_terms(q, qd)
        return m @ a + c + g

    blocks = model._inertial_force_jacobians(q, qd, a)
    step = 1e-5
    difference = (
        effort(q + step * dq, qd + step * dqd) - effort(q - step * dq, qd - step * dqd)
    ) / (2 * step)
    assert_allclose(
        blocks[0] @ dq + blocks[1] @ dqd,
        difference,
        rtol=1e-6,
        atol=1e-9,
        equal_nan=False,
    )
    y = model.pack_state(q, qd)
    with custom_jvp_mode(False):
        expected = jax.jacfwd(lambda y: model._forward_dynamics(0.0, y, (None, a)))(y)
    with custom_jvp_mode(True):
        actual = model.forward_dynamics_state_jacobian(0.0, y, (None, a))
    assert_allclose(actual, expected, rtol=1e-7, atol=1e-8, equal_nan=False)
    jax.clear_caches()


@pytest.mark.parametrize("family", ["pcs", "gvs"])
def test_velocity_only_terms_use_analytical_rule(family, monkeypatch):
    from soromox.systems import _dynamics

    model = _model(family, "floating")
    q = (
        jnp.full(model.num_coordinates, 0.02)
        .at[:4]
        .set(jnp.array([0.1, -0.2, 0.1, 1.0]))
    )
    qd = jnp.linspace(-0.1, 0.1, model.num_velocities)
    with custom_jvp_mode(False):
        expected = jax.jvp(
            lambda qd: model._assemble_dynamics_terms(q, qd), (qd,), (0.2 * qd,)
        )[1]

    def forbidden(*args, **kwargs):
        raise AssertionError("Velocity-only state request selected inertial AD")

    monkeypatch.setattr(_dynamics, "ad_terms_jvp", forbidden)
    with custom_jvp_mode(True):
        actual = jax.jit(
            lambda qd: jax.jvp(
                lambda qd: model.dynamics_terms(q, qd), (qd,), (0.2 * qd,)
            )[1]
        )(qd)
    for a, e in zip(actual, expected, strict=True):
        assert_allclose(a, e, rtol=1e-7, atol=1e-9)
    jax.clear_caches()


@pytest.mark.parametrize("forward", [False, True])
def test_pcs_analytical_selection_is_device_independent(forward, monkeypatch):
    from soromox.systems.pcs import _derivatives

    model = _model("pcs", "standard")

    def device_override(*args, cpu, default, **kwargs):
        return default(*args)

    monkeypatch.setattr(jax.lax, "platform_dependent", device_override)
    primals = (
        (model, 0.0, jnp.zeros(model.state_size), None)
        if forward
        else (
            model,
            jnp.zeros(model.num_coordinates),
            jnp.zeros(model.num_velocities),
            jnp.zeros(model.num_velocities),
        )
    )
    tangents = (
        (None, None, jnp.ones(model.state_size), None)
        if forward
        else (None, jnp.ones(model.num_coordinates), None, None)
    )

    def compose(primals, tangents, **kwargs):
        action = "inertial_state_action" if forward else "inertial_effort_action"
        assert kwargs.get(action) is not None
        return True

    assert _derivatives._select_rule(compose, primals, tangents, forward=forward)


@pytest.mark.parametrize("family", ["pcs", "gvs"])
@pytest.mark.parametrize("custom", [False, True])
def test_floating_products_share_motion_sweeps_without_mass_assembly(
    family, custom, monkeypatch
):
    """Term products need one sweep; inverse products need no mass matrix."""
    from soromox.systems import _inertia_derivatives

    model = _floating_model(family, custom)
    q = jnp.linspace(-0.03, 0.04, model.num_coordinates)
    q = q.at[:4].set(jnp.array([0.2, -0.1, 0.3, -1.1]))
    qd = jnp.linspace(0.03, -0.02, model.num_velocities)
    qdd = jnp.linspace(-0.04, 0.06, model.num_velocities)
    inputs = (q, qd, qdd)
    tangents = tuple(jnp.sin(jnp.arange(x.size) + 0.2) * 0.03 for x in inputs)

    def evaluate(q, qd, qdd):
        return model.dynamics_terms(q, qd), model.inverse_dynamics(q, qd, qdd)

    def products(*point):
        value, tangent = jax.jvp(evaluate, point, tangents)
        reverse = jax.vjp(evaluate, *point)[1](jax.tree.map(jnp.ones_like, value))
        matrices = tuple(
            transform(model.inverse_dynamics, argnums=(0, 1, 2))(*point)
            for transform in (jax.jacfwd, jax.jacrev)
        )
        return value, tangent, reverse, matrices

    with custom_jvp_mode(False):
        expected = jax.jit(products)(*inputs)
    jax.clear_caches()

    def forbidden(*args, **kwargs):
        raise AssertionError("Directional rules repeated inertial assembly")

    # These are the two costly paths that the shared recurrence replaces.
    monkeypatch.setattr(type(model), "_assemble_dynamics_terms", forbidden)
    monkeypatch.setattr(_inertia_derivatives, "inertial_force_directions", forbidden)
    with custom_jvp_mode(True):
        actual = jax.jit(products)(*inputs)
    for result, reference in zip(
        jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True
    ):
        assert_allclose(result, reference, rtol=3e-7, atol=2e-8, equal_nan=False)
    jax.clear_caches()


@pytest.mark.parametrize("family", ["pcs", "gvs"])
def test_inverse_mixed_parameter_state_and_acceleration_directions(family, monkeypatch):
    from soromox.systems import _inertia_derivatives

    model = _model(family, "floating")
    q = jnp.linspace(-0.02, 0.03, model.num_coordinates)
    q = q.at[:4].set(jnp.array([0.1, -0.2, 0.05, 1.2]))
    qd = jnp.linspace(-0.02, 0.04, model.num_velocities)
    qdd = jnp.linspace(0.03, -0.05, model.num_velocities)
    inputs = (jnp.array(1.0), q, qd, qdd)
    tangents = tuple(jnp.full_like(x, 0.02) for x in inputs)

    density = (
        jnp.stack([segment.link.density for segment in model.params.segments])
        if family == "gvs"
        else model.params.link.density
    )

    def inverse(scale, q, qd, qdd):
        updated = model.update_link_params(density=scale * density)
        return updated.inverse_dynamics(q, qd, qdd)

    evaluate = jax.jit(lambda *x: jax.jvp(inverse, x, tangents))
    with custom_jvp_mode(False):
        expected = evaluate(*inputs)
    jax.clear_caches()

    def forbidden(*args, **kwargs):
        raise AssertionError("Parameter direction entered the state-only recurrence")

    monkeypatch.setattr(_inertia_derivatives, "inertial_force_pushforward", forbidden)
    with custom_jvp_mode(True):
        actual = evaluate(*inputs)
    for result, reference in zip(actual, expected, strict=True):
        assert_allclose(result, reference, rtol=3e-7, atol=2e-8, equal_nan=False)
    jax.clear_caches()


@pytest.mark.parametrize(
    "family,kind",
    [
        ("pcs", "standard"),
        ("pcs", "floating"),
        ("pcs", "custom_inertia"),
        ("gvs", "standard"),
        ("gvs", "floating"),
    ],
)
@pytest.mark.parametrize("matrices", [False, True])
@pytest.mark.parametrize("operation", ["forward", "inverse"])
def test_inertia_dispatch_separates_products_and_matrices(
    family, kind, matrices, operation, monkeypatch
):
    """Check separate scalar-product and full-matrix derivative dispatch.

    Args:
        family: Parametrized model family.
        kind: Parametrized model layout and physics.
        matrices: Whether to check matrix rather than scalar-product dispatch.
        operation: Forward or inverse dynamics operation under test.
        monkeypatch: Pytest fixture installing dispatch sentinels.

    Returns:
        None; assertions compare results and enforce the expected dispatch.
    """
    from soromox.systems import _inertia_derivatives

    model = _model(family, kind)
    q = jnp.linspace(-0.02, 0.03, model.num_coordinates)
    if model.floating_base:
        q = q.at[:4].set(jnp.array([0.2, -0.1, 0.3, 1.1]))
    qd = jnp.linspace(-0.03, 0.04, model.num_velocities)
    state = model.pack_state(q, qd)

    def f(y):
        if operation == "forward":
            return model.forward_dynamics(0.0, y)
        q, qd, _ = model.split_state(y)
        return model.inverse_dynamics(q, qd, 0.2 * qd)

    def query(y):
        if matrices:
            return jax.jacfwd(f)(y), jax.jacrev(f)(y)
        return jax.jvp(f, (y,), (jnp.cos(y) * 0.03,)), jax.vjp(f, y)[1](
            jnp.full_like(f(y), 0.1)
        )

    with custom_jvp_mode(False):
        expected = jax.jit(query)(state)
    jax.clear_caches()

    def forbidden(*args, **kwargs):
        raise AssertionError("Inertia dispatch selected the wrong direction kernel")

    monkeypatch.setattr(
        _inertia_derivatives,
        "_scalar_inertial_action" if matrices else "_column_inertial_action",
        forbidden,
    )
    if matrices:
        monkeypatch.setattr(_inertia_derivatives, "inertial_force_pullback", forbidden)
    if family == "gvs" and matrices and operation == "forward":
        from soromox.systems.gvs import _derivatives as gvs_derivatives

        monkeypatch.setattr(gvs_derivatives, "_prepared_state_action", forbidden)
    with custom_jvp_mode(True):
        actual = jax.jit(query)(state)
    for value, reference in zip(
        jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True
    ):
        assert_allclose(value, reference, rtol=3e-7, atol=2e-8, equal_nan=False)
    jax.clear_caches()


@pytest.mark.parametrize("family", ["pcs", "gvs"])
@pytest.mark.parametrize("operation", ["forward", "inverse"])
def test_floating_direction_dispatch_float32(family, operation):
    """Preserve float32 products and full matrices through the primitive boundary."""
    import equinox as eqx

    model = jax.tree.map(
        lambda x: x.astype(jnp.float32) if eqx.is_inexact_array(x) else x,
        # Full sectional inertia keeps the float32 solve well-conditioned.
        _model(family, "floating").update_link_params(
            length=jnp.array([1.0]),
            sectional_inertia=jnp.eye(6)[None],
            tip_inertia=0.1 * jnp.eye(6)[None],
        ),
    )
    q = jnp.linspace(-0.02, 0.03, model.num_coordinates, dtype=jnp.float32)
    q = q.at[:4].set(jnp.array([0.2, -0.1, 0.3, 1.1], dtype=jnp.float32))
    qd = jnp.linspace(-0.03, 0.04, model.num_velocities, dtype=jnp.float32)
    y = model.pack_state(q, qd)

    def f(y):
        if operation == "forward":
            return model.forward_dynamics(0.0, y)
        q, qd, _ = model.split_state(y)
        return model.inverse_dynamics(q, qd, 0.2 * qd)

    def evaluate(y):
        return (
            jax.jvp(f, (y,), (jnp.cos(y) * 0.03,)),
            jax.vjp(f, y)[1](jnp.full_like(f(y), 0.1)),
            jax.jacfwd(f)(y),
            jax.jacrev(f)(y),
        )

    with jax.default_matmul_precision("highest"):
        with custom_jvp_mode(False):
            expected = jax.jit(evaluate)(y)
        jax.clear_caches()
        with custom_jvp_mode(True):
            actual = jax.jit(evaluate)(y)
    for value, reference in zip(
        jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True
    ):
        assert value.dtype == jnp.float32
        # Float32 solves amplify roundoff in small Jacobian entries. The
        # float64 dispatch tests check the derivative formulas more tightly.
        assert_allclose(value, reference, rtol=4e-4, atol=1e-4, equal_nan=False)
    jax.clear_caches()


@pytest.mark.parametrize("family", ["pcs", "gvs"])
@pytest.mark.parametrize("operation", ["forward", "inverse"])
def test_floating_state_batches_and_hessian_vectors(family, operation):
    """Compose the inertia primitive with state batches and higher derivatives."""
    model = _model(family, "floating")
    q = jnp.linspace(-0.02, 0.03, model.num_coordinates)
    q = q.at[:4].set(jnp.array([0.2, -0.1, 0.3, 1.1]))
    qd = jnp.linspace(-0.03, 0.04, model.num_velocities)
    y = model.pack_state(q, qd)
    weights = jnp.linspace(
        -0.02, 0.03, y.size if operation == "forward" else model.num_velocities
    )
    direction = jnp.cos(y) * 0.01

    def f(y):
        if operation == "forward":
            return model.forward_dynamics(0.0, y)
        q, qd, _ = model.split_state(y)
        return model.inverse_dynamics(q, qd, 0.2 * qd)

    def query(y):
        matrices = jax.vmap(jax.jacfwd(f))(jnp.stack((y, y + direction)))
        hvp = jax.jvp(jax.grad(lambda x: weights @ f(x)), (y,), (direction,))[1]
        return matrices, hvp

    with custom_jvp_mode(False):
        expected = jax.jit(query)(y)
    jax.clear_caches()
    with custom_jvp_mode(True):
        actual = jax.jit(query)(y)
    for value, reference in zip(
        jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True
    ):
        assert_allclose(value, reference, rtol=3e-6, atol=2e-7, equal_nan=False)
    jax.clear_caches()


@pytest.mark.parametrize(
    "family,kind",
    [
        ("pcs", "standard"),
        ("pcs", "floating"),
        ("pcs", "custom_inertia"),
        ("pcs", "rigid"),
        ("gvs", "standard"),
        ("gvs", "floating"),
        ("gvs", "rigid"),
    ],
)
@pytest.mark.parametrize("operation", ["forward", "inverse"])
def test_dynamics_vjp_uses_shared_reverse_recurrence(
    family, kind, operation, monkeypatch
):
    """Check that scalar dynamics pullbacks use the analytical reverse recurrence.

    Args:
        family: Parametrized model family.
        kind: Parametrized model layout and physics.
        operation: Forward or inverse dynamics operation under test.
        monkeypatch: Pytest fixture installing dispatch sentinels.

    Returns:
        None; assertions compare results and enforce the expected dispatch.
    """
    from soromox.systems import _inertia_derivatives

    model = _model(family, kind)
    q = jnp.linspace(-0.02, 0.03, model.num_coordinates)
    if model.floating_base:
        q = q.at[:4].set(jnp.array([0.2, -0.1, 0.3, 1.1]))
    qd = jnp.linspace(-0.03, 0.04, model.num_velocities)
    qdd = 0.2 * qd
    weights = jnp.sin(jnp.arange(qd.size) + 0.3)

    def evaluate(q, qd, qdd):
        if operation == "forward":
            y = model.pack_state(q, qd)
            u = jnp.full(model.num_actuators, 0.03)

            def forward(y, u, external):
                return model.forward_dynamics(0.0, y, (u, external))

            value, pullback = jax.vjp(forward, y, u, qdd)
            return value, pullback(jnp.sin(jnp.arange(y.size) + 0.3))
        value, pullback = jax.vjp(model.inverse_dynamics, q, qd, qdd)
        return value, pullback(weights)

    with custom_jvp_mode(False):
        expected = jax.jit(evaluate)(q, qd, qdd)
    jax.clear_caches()

    def forbidden(*args, **kwargs):
        raise AssertionError(
            "Dynamics VJP transposed the global directional recurrence"
        )

    monkeypatch.setattr(_inertia_derivatives, "_scalar_inertial_action", forbidden)
    if family == "gvs" and operation == "forward":
        from soromox.systems.gvs import _derivatives as gvs_derivatives

        monkeypatch.setattr(gvs_derivatives, "_prepared_state_action", forbidden)
    with custom_jvp_mode(True):
        actual = jax.jit(evaluate)(q, qd, qdd)
    for result, reference in zip(
        jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True
    ):
        assert_allclose(result, reference, rtol=3e-7, atol=2e-8, equal_nan=False)
    jax.clear_caches()


@pytest.mark.parametrize("kind", ["standard", "floating", "custom_inertia", "rigid"])
def test_gvs_forward_product_prepares_motion_once(kind, monkeypatch):
    """Check that a GVS forward product prepares local motion once.

    Args:
        kind: Parametrized model layout and physics.
        monkeypatch: Pytest fixture installing dispatch sentinels.

    Returns:
        None; assertions compare results and enforce the expected dispatch.
    """
    model = _model("gvs", kind)
    q = jnp.full(model.num_coordinates, 0.02)
    if model.floating_base:
        q = q.at[:4].set(jnp.array([0.12, -0.2, 0.1, 1.1]))
    y = model.pack_state(q, jnp.full(model.num_velocities, 0.01))
    direction = jnp.sin(jnp.arange(y.size) + 0.2) * 0.03

    def product(y):
        """Evaluate a state JVP for the captured GVS model.

        Args:
            y: Packed configuration and velocity.

        Returns:
            Primal state derivative and its directional derivative.
        """
        return jax.jvp(
            lambda state: model.forward_dynamics(0.0, state), (y,), (direction,)
        )

    with custom_jvp_mode(False):
        expected = jax.jit(product)(y)
    jax.clear_caches()
    original = GVS._recursive_state_pushforward_nodes
    calls = []

    def prepare(*args):
        """Count calls to the original local-motion preparation.

        Args:
            *args: Model and state-direction arguments forwarded to the original helper.

        Returns:
            The original helper result, after recording one invocation.
        """
        calls.append(True)
        return original(*args)

    def forbidden(*args):
        """Reject duplicate primal assembly during the forward JVP.

        Args:
            *args: Arguments supplied to the forbidden assembly path.

        Returns:
            Never returns; raises AssertionError if invoked.
        """
        raise AssertionError("Forward JVP repeated primal motion preparation")

    monkeypatch.setattr(GVS, "_recursive_state_pushforward_nodes", prepare)
    monkeypatch.setattr(GVS, "_assemble_dynamics_terms", forbidden)
    with custom_jvp_mode(True):
        actual = jax.jit(product)(y)
    assert len(calls) == 1
    for value, reference in zip(actual, expected, strict=True):
        assert_allclose(value, reference, rtol=3e-7, atol=2e-8, equal_nan=False)
    jax.clear_caches()


@pytest.mark.parametrize("kind", ["standard", "floating"])
def test_shared_gvs_forward_motion_preserves_second_derivatives(kind):
    """Check second derivatives through the shared GVS motion preparation.

    Args:
        kind: Parametrized model layout and physics.

    Returns:
        None; assertions compare results and enforce the expected dispatch.
    """
    model = _model("gvs", kind)
    q = jnp.full(model.num_coordinates, 0.02)
    if model.floating_base:
        q = q.at[:4].set(jnp.array([0.12, -0.2, 0.1, 1.1]))
    y = model.pack_state(q, jnp.full(model.num_velocities, 0.01))
    direction = jnp.sin(jnp.arange(y.size) + 0.2) * 0.03
    seed = jnp.cos(jnp.arange(y.size) + 0.4)

    def product(state):
        """Differentiate a scalar dynamics gradient along the captured direction.

        Args:
            state: Packed configuration and velocity.

        Returns:
            Scalar-loss gradient and its directional derivative.
        """
        gradient = jax.grad(lambda x: jnp.vdot(seed, model.forward_dynamics(0.0, x)))
        return jax.jvp(gradient, (state,), (direction,))

    with custom_jvp_mode(False):
        expected = jax.jit(product)(y)
    jax.clear_caches()
    with custom_jvp_mode(True):
        actual = jax.jit(product)(y)
    for value, reference in zip(actual, expected, strict=True):
        assert_allclose(value, reference, rtol=2e-6, atol=2e-7, equal_nan=False)
    jax.clear_caches()
