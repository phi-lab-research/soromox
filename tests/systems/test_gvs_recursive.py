"""Independent mechanics, derivative and API checks for virtual-joint GVS."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from soromox.systems import (
    GVS,
    FixedBasisStrainParameterization,
    GVSSegment,
    JointSpec,
    LinkSpec,
)
from soromox.systems.components.inertia import spatial_inertia, spatial_mass_action
from soromox.systems.gvs import _dynamics
from soromox.utils.lie_algebra import se3

jax.config.update("jax_enable_x64", True)


@eqx.filter_jit
def quadrature_reference(model, q, v):
    """Direct quadrature projection, independent of the backward force sweep."""
    nodes, initial, _ = _dynamics._prepare(model, q, v)
    j, velocity, bias, gravity = _dynamics._motion(nodes, initial)
    ij = spatial_mass_action(nodes.inertias, j)
    force = spatial_mass_action(nodes.inertias, bias) + jax.vmap(se3.coadjoint_action)(
        velocity, spatial_mass_action(nodes.inertias, velocity)
    )
    gravity_force = -spatial_mass_action(nodes.inertias, gravity)
    return (
        jnp.einsum("nki,nkj->ij", j, ij),
        jnp.einsum("nki,nk->i", j, force),
        jnp.einsum("nki,nk->i", j, gravity_force),
    )


def varied_model(floating=False, full=False, scaled=True):
    """Exercise all joint/basis families and different quadrature/DOF counts."""
    joints = (
        "fixed",
        "revolute",
        "prismatic",
        "helical",
        "cylindrical",
        "planar",
        "spherical",
        "free",
    )
    bases = ("monomial", "legendre", "chebyshev", "fourier", "gaussian", "imq")
    segments = [
        GVSSegment(
            link=LinkSpec.circular(
                length=0.08 + 0.01 * i,
                radius=0.01,
                density=950.0,
                young_modulus=2.0e5,
                shear_modulus=7.0e4,
                material_damping_coefficient=0.01,
                reference_strain=[0.03, -0.02, 0.01, 1.0, 0.01, -0.02],
            ),
            joint=JointSpec(type=joint, axis="y", plane="xz", pitch=0.02),
            strain_parameterization=FixedBasisStrainParameterization(
                family=bases[i % 6],
                strain_components=tuple(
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
                        np.roll([1, 1, 0, 1, 0, 0], i).tolist(),
                        strict=True,
                    )
                    if active
                ),
                order=i % 2 + 1,
            ),
            num_gauss_points=5 + i % 3,
        )
        for i, joint in enumerate(joints)
    ]
    model = GVS.from_segments(
        segments,
        floating_base=floating,
        scale_rotational_basis_by_length=scaled,
        backend="jax",
    )
    if full:
        section = spatial_inertia(
            jnp.linspace(0.15, 0.3, 8),
            jnp.tile(jnp.array([0.001, -0.003, 0.002]), (8, 1)),
            jnp.tile(jnp.diag(jnp.array([2.0e-5, 3.0e-5, 4.0e-5])), (8, 1, 1)),
        )
        tip = spatial_inertia(
            jnp.linspace(0.01, 0.02, 8),
            jnp.tile(jnp.array([0.01, -0.003, 0.002]), (8, 1)),
            jnp.tile(jnp.eye(3) * 1.0e-6, (8, 1, 1)),
        )
        model = model.update_link_params(sectional_inertia=section, tip_inertia=tip)
    return model


def state(model):
    q = 0.025 * jnp.sin(jnp.arange(model.num_internal_dofs) + 0.3)
    q = (
        model.pack_configuration(
            q, base_pose=jnp.array([0.1, -0.2, 0.05, 1.0, 0.1, -0.1, 0.03])
        )
        if model.floating_base
        else q
    )
    q = model.normalize_configuration(q)
    v = 0.1 * jnp.cos(jnp.arange(model.num_velocities) + 0.7)
    return q, v


@pytest.mark.parametrize(
    "floating,full,scaled",
    [
        (False, False, False),
        (False, True, True),
        (True, False, True),
        (True, True, False),
    ],
)
def test_recursive_general_models(floating, full, scaled):
    model = varied_model(floating, full, scaled)
    q, v = state(model)
    for qi, vi in (
        (q, v),
        (
            model.pack_configuration(
                jnp.zeros(model.num_internal_dofs),
                **({"base_pose": q[:7]} if floating else {}),
            ),
            jnp.zeros_like(v),
        ),
    ):
        expected = quadrature_reference(model, qi, vi)
        actual = model.dynamics_terms(qi, vi, backend="jax")
        for a, b in zip(actual, expected, strict=True):
            assert_allclose(a, b, rtol=2.0e-9, atol=2.0e-11)
        assert_allclose(actual[0], actual[0].T, rtol=2.0e-9, atol=2.0e-11)
        acceleration = 0.03 * jnp.sin(jnp.arange(model.num_velocities))
        assert_allclose(
            _dynamics.inverse_dynamics(model, q=qi, v=vi, a=acceleration),
            expected[0] @ acceleration + expected[1] + expected[2],
            rtol=2.0e-9,
            atol=2.0e-11,
        )

        assert_allclose(
            model.inverse_dynamics(qi, vi, acceleration),
            expected[0] @ acceleration
            + expected[1]
            + expected[2]
            + model.passive_force(qi, vi),
            rtol=2.0e-9,
            atol=2.0e-11,
        )


def small_model():
    return GVS.from_segments(
        [
            GVSSegment(
                link=LinkSpec.circular(
                    length=0.2,
                    radius=0.015,
                    density=1000.0,
                    young_modulus=1.0e6,
                    shear_modulus=3.5e5,
                    material_damping_coefficient=0.1,
                    reference_strain=[0.02, -0.01, 0.03, 1.0, 0.0, 0.0],
                ),
                joint=JointSpec(type="spherical"),
                strain_parameterization=FixedBasisStrainParameterization(
                    family="legendre",
                    strain_components=(
                        "kappa_x",
                        "kappa_y",
                        "kappa_z",
                        "sigma_x",
                        "sigma_y",
                        "sigma_z",
                    ),
                    order=1,
                ),
                num_gauss_points=5,
            )
        ],
        backend="jax",
        scale_rotational_basis_by_length=True,
    )


def test_spatial_kinematics_and_mass_as_inverse_dynamics_derivative():
    """Check body motion and the inertia derivative of inverse dynamics.

    Args:
        None.

    Returns:
        None; assertions compare independent kinematics and mass evaluations.
    """
    model = small_model()
    q, v = state(model)
    nodes, initial, (transforms, base_pose) = _dynamics._prepare(model, q, v)
    jacobians, velocities, biases, _ = _dynamics._motion(nodes, initial)
    poses = base_pose @ jax.lax.associative_scan(jnp.matmul, transforms)
    g, j, jd = model.integration_kinematics(q, v)
    assert_allclose(poses[1:], g[0], rtol=1.0e-10, atol=1.0e-12)
    assert_allclose(jacobians[1:], j[0], rtol=1.0e-10, atol=1.0e-12)
    assert_allclose(velocities, jacobians @ v, rtol=1.0e-10, atol=1.0e-12)
    assert_allclose(biases[1:], jd[0] @ v, rtol=1.0e-9, atol=1.0e-11)
    m = jax.jacfwd(lambda a: _dynamics.inverse_dynamics(model, q, v, a))(
        jnp.zeros_like(v)
    )
    assert_allclose(m, model.inertia_matrix(q), rtol=1.0e-9, atol=1.0e-11)


def test_jvp_vjp_batch_and_parameter_updates():
    model = small_model()
    q, v = state(model)

    def current(q, v):
        return quadrature_reference(model, q, v)

    def proposed(q, v):
        return model.dynamics_terms(q, v, backend="jax")

    tangent_q, tangent_v = jnp.cos(q), jnp.sin(v)
    expected_jvp = jax.jvp(current, (q, v), (tangent_q, tangent_v))[1]
    actual_jvp = jax.jvp(proposed, (q, v), (tangent_q, tangent_v))[1]
    for a, b in zip(actual_jvp, expected_jvp, strict=True):
        assert_allclose(a, b, rtol=1.0e-8, atol=1.0e-10)

    def objective(fn, q, v):
        m, c, g = fn(q, v)
        return jnp.sum(m * m) + jnp.dot(c, c) + jnp.dot(g, g)

    for a, b in zip(
        jax.grad(lambda q, v: objective(proposed, q, v), (0, 1))(q, v),
        jax.grad(lambda q, v: objective(current, q, v), (0, 1))(q, v),
        strict=True,
    ):
        assert_allclose(a, b, rtol=1.0e-8, atol=1.0e-10)
    batched = model.dynamics_terms(
        jnp.stack((q, q * 0.7)), jnp.stack((v, v * 0.5)), backend="jax"
    )
    for a, b in zip(
        batched,
        jax.vmap(current)(jnp.stack((q, q * 0.7)), jnp.stack((v, v * 0.5))),
        strict=True,
    ):
        assert_allclose(a, b, rtol=1.0e-9, atol=1.0e-11)

    def density_objective(density, fn):
        updated = model.update_link_params(density=density)
        return jnp.sum(fn(updated, q, v)[0])

    for fn in (
        lambda m, q, v: m.dynamics_terms(q, v, backend="jax"),
        quadrature_reference,
    ):
        gradient = jax.grad(lambda density, fn=fn: density_objective(density, fn))(
            model.params._pack(model.structure).link.density
        )
        assert_allclose(
            gradient[0],
            jnp.sum(current(q, v)[0])
            / model.params._pack(model.structure).link.density[0],
            rtol=1.0e-9,
            atol=1.0e-11,
        )
    model = model.update_link_params(
        density=model.params._pack(model.structure).link.density
    )
    traces = []

    @eqx.filter_jit
    def evaluate(m):
        traces.append(1)
        return m.dynamics_terms(q, v, backend="jax")

    first = evaluate(model)
    second = evaluate(
        model.update_link_params(
            density=2 * model.params._pack(model.structure).link.density
        )
    )
    assert len(traces) == 1
    for a, b in zip(second, first, strict=True):
        assert_allclose(a, 2 * b, rtol=1.0e-9, atol=1.0e-11)


def test_forward_dynamics_and_external_forces():
    model = small_model()
    q, v = state(model)
    y = model.pack_state(q, v)
    u = jnp.linspace(0.01, 0.03, model.num_actuators)
    external = jnp.linspace(-0.01, 0.01, model.num_velocities)
    for args in (None, (u,), (u, external)):
        result = model.forward_dynamics(0.0, y, args, backend="jax")
        qdot, acceleration, _ = model.split_state(result)
        m, c, g = quadrature_reference(model, q, v)
        applied = (
            jnp.zeros_like(v)
            if args is None
            else model.actuation_force(q, args[0], v=v, backend="jax")
        )
        if args is not None and len(args) == 2:
            applied = applied + args[1]
        assert_allclose(
            m @ acceleration + c + g + model.passive_force(q, v),
            applied,
            rtol=2.0e-8,
            atol=1.0e-8,
        )
        assert_allclose(
            qdot, model.configuration_derivative(q, v), rtol=1.0e-10, atol=1.0e-12
        )


def test_rigid_links_padding():
    segments = [
        GVSSegment(
            link=LinkSpec.circular(
                length=0.2,
                radius=0.01,
                density=1000.0,
                young_modulus=1.0e6,
                shear_modulus=3.0e5,
                reference_strain=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            ),
            joint=JointSpec(type=joint),
            strain_parameterization=FixedBasisStrainParameterization(
                family="legendre", strain_components=(), order=0
            ),
            num_gauss_points=count,
        )
        for joint, count in (("spherical", 5), ("revolute", 7))
    ]
    model = GVS.from_segments(segments, max_dof=10, max_num_gauss_points=9)
    q, v = state(model)
    for a, b in zip(
        quadrature_reference(model, q, v),
        model.dynamics_terms(q, v, backend="jax"),
        strict=True,
    ):
        assert_allclose(a, b, rtol=1.0e-9, atol=1.0e-11)


def test_invalid_shapes():
    model = small_model()
    q, v = state(model)
    with pytest.raises(ValueError):
        model.dynamics_terms(q[None], jnp.stack((v, v)), backend="jax")
    with pytest.raises(ValueError):
        model.dynamics_terms(q[:-1], v, backend="jax")


@pytest.mark.parametrize("analytical", [False, True])
def test_public_inverse_dynamics_state_derivatives(analytical):
    """The value-only public inverse sweep preserves both derivative modes."""
    from soromox import custom_jvp_mode

    model = small_model()
    q, v = state(model)
    a = 0.03 * jnp.cos(v)

    def reference(q, v, a):
        m, c, g = quadrature_reference(model, q, v)
        return m @ a + c + g + model.passive_force(q, v)

    point = (q, v, a)
    direction = (jnp.cos(q), jnp.sin(v), jnp.cos(a))
    with custom_jvp_mode(analytical):
        expected = jax.jvp(reference, point, direction)
        actual = jax.jvp(model.inverse_dynamics, point, direction)
        for x, y in zip(actual, expected, strict=True):
            assert_allclose(x, y, rtol=2e-8, atol=2e-10)
        cotangent = jnp.sin(jnp.arange(v.size))
        expected_vjp = jax.vjp(reference, *point)[1](cotangent)
        actual_vjp = jax.vjp(model.inverse_dynamics, *point)[1](cotangent)
        for x, y in zip(actual_vjp, expected_vjp, strict=True):
            assert_allclose(x, y, rtol=2e-8, atol=2e-10)


@pytest.mark.parametrize("dimension", [6, 24, 54])
def test_mass_solve_batching_and_derivatives(dimension):
    """Check the mass solve against its implicit equation and batching contract."""
    model = small_model()
    x = jnp.arange(dimension, dtype=jnp.float64)
    seed = jnp.sin(x[:, None] + 0.7 * x[None, :])
    mass = seed @ seed.T + jnp.diag(1.0 + x)
    rhs = jnp.cos(x)
    dm = 0.01 * (seed + seed.T)
    db = 0.02 * jnp.sin(x)
    solve = jax.jit(lambda matrix, vector: model._solve_inertia(matrix, vector))
    value, tangent = jax.jvp(solve, (mass, rhs), (dm, db))
    assert_allclose(mass @ value, rhs, rtol=1e-10, atol=1e-11)
    assert_allclose(mass @ tangent, db - dm @ value, rtol=1e-10, atol=1e-11)
    cotangent = jnp.sin(x + 0.3)
    _, pullback = jax.vjp(solve, mass, rhs)
    grad_mass, grad_rhs = pullback(cotangent)
    assert_allclose(
        jnp.vdot(cotangent, tangent),
        jnp.vdot(grad_mass, dm) + jnp.vdot(grad_rhs, db),
        rtol=1e-10,
        atol=1e-11,
    )
    scale = 1.0 + jnp.arange(6).reshape(2, 3, 1) * 0.01
    matrices = mass * scale[..., None]
    vectors = rhs * scale
    batched = jax.jit(jax.vmap(jax.vmap(model._solve_inertia)))(matrices, vectors)
    assert_allclose(
        batched, jnp.broadcast_to(value, batched.shape), rtol=1e-10, atol=1e-11
    )
