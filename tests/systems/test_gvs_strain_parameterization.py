"""Public strain coordinates, grouped ownership, and the linear execution adapter."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from soromox import custom_jvp_mode
from soromox.execution.warp.gvs.operands import GVSOperands
from soromox.systems import (
    GVS,
    FixedBasisStrainParameterization,
    GVSSegment,
    JointSpec,
    LinkSpec,
    StrainBasisSpec,
    StrainParameterization,
)

jax.config.update("jax_enable_x64", True)


def _segment(
    *, family="legendre", reversed_components=False, legacy=False, explicit=False
):
    components = (
        ("sigma_x", "kappa_y") if reversed_components else ("kappa_y", "sigma_x")
    )
    field = FixedBasisStrainParameterization(
        family=family, components=components, order=(1, 1)
    )
    matrix = np.diag(np.arange(1, field.num_coordinates + 1, dtype=float))
    # Give both models the same physical constitutive law.
    permutation = np.asarray(field.column_order)
    matrix = matrix[permutation[:, None], permutation[None, :]]
    material = (
        {"stiffness": matrix, "damping": 0.02 * matrix}
        if explicit
        else {
            "young_modulus": 2e3,
            "shear_modulus": 1e3,
            "material_damping_coefficient": 0.01,
        }
    )
    return GVSSegment(
        joint=JointSpec.revolute(axis="x"),
        link=LinkSpec.circular(
            length=0.2,
            radius=0.02,
            density=1000.0,
            reference_strain=[0.1, 0.0, 0.0, 1.0, 0.0, 0.0],
            **material,
        ),
        **(
            {"basis": StrainBasisSpec(family, field.strain_selector, field.basis_order)}
            if legacy
            else {"strain_parameterization": field}
        ),
        num_gauss_points=5,
    )


def test_linear_value_and_coordinate_metadata():
    field = FixedBasisStrainParameterization(
        components=("sigma_x", "kappa_y"), order=(0, 2)
    )
    assert field.num_coordinates == 4
    assert field.coordinate_names == (
        "sigma_x[0]",
        "kappa_y[0]",
        "kappa_y[1]",
        "kappa_y[2]",
    )
    q = jnp.array([0.1, 0.2, 0.3, 0.4])
    s_normalized = jnp.array(0.3)
    z = 2 * s_normalized - 1
    expected = jnp.array(
        [0.0, q[1] + q[2] * z + q[3] * (3 * z**2 - 1) / 2, 0.0, q[0], 0.0, 0.0]
    )
    assert_allclose(jax.jit(field.increment)(s_normalized, q), expected)
    assert_allclose(
        jax.jacfwd(field.increment, argnums=1)(s_normalized, q),
        field.basis(s_normalized),
    )
    assert_allclose(
        jax.jacfwd(jax.jacfwd(field.increment, argnums=1), argnums=1)(s_normalized, q),
        0.0,
    )


def _basis_reference(field, s, derivative):
    """Independent NumPy functions in the public component and slot order."""
    rows = ("kappa_x", "kappa_y", "kappa_z", "sigma_x", "sigma_y", "sigma_z")
    result = np.zeros((6, field.num_coordinates))
    offset = 0
    for component, order, width in zip(
        field.components, field.order, field.widths, strict=True
    ):
        for n in range(width):
            if field.family in ("legendre", "chebyshev"):
                polynomial = (
                    np.polynomial.legendre.Legendre
                    if field.family == "legendre"
                    else np.polynomial.chebyshev.Chebyshev
                ).basis(n)
                value = 2**derivative * polynomial.deriv(derivative)(2 * s - 1)
            elif field.family == "monomial":
                value = np.polynomial.Polynomial.basis(n).deriv(derivative)(s)
            elif field.family == "fourier":
                if n == 0:
                    value = float(derivative == 0)
                else:
                    frequency = 2 * np.pi * ((n + 1) // 2)
                    phase = frequency * s + derivative * np.pi / 2
                    value = frequency**derivative * (
                        np.cos(phase) if n % 2 else np.sin(phase)
                    )
            elif order == 0:
                value = float(derivative == 0)
            else:
                distance = s - n / order
                coefficient = (
                    2 * np.sqrt(np.log(2))
                    if field.family == "gaussian"
                    else 2 * np.sqrt(3)
                ) * order
                square = coefficient**2
                if field.family == "gaussian":
                    profile = np.exp(-square * distance**2)
                    value = (
                        profile,
                        -2 * square * distance * profile,
                        (4 * square**2 * distance**2 - 2 * square) * profile,
                    )[derivative]
                else:
                    scaled = 1 + square * distance**2
                    value = (
                        scaled**-0.5,
                        -square * distance * scaled**-1.5,
                        -square * scaled**-1.5
                        + 3 * square**2 * distance**2 * scaled**-2.5,
                    )[derivative]
            result[rows.index(component), offset + n] = value
        offset += width
    return result


@pytest.mark.parametrize(
    "family", ["monomial", "legendre", "chebyshev", "fourier", "gaussian", "imq"]
)
def test_fixed_basis_values_and_abscissa_derivatives(family):
    for order in (0, 2, 9):
        field = FixedBasisStrainParameterization(
            family=family,
            components=("sigma_y", "kappa_z"),
            order=(order, max(order - 1, 0)),
        )
        points = jnp.array([0.0, 0.19, 0.5, 1.0])
        weights = (
            jnp.arange(6 * field.num_coordinates, dtype=float).reshape(6, -1) / 100
        )

        def evaluate(s, field=field, weights=weights):
            value, first = jax.jvp(field.basis, (s,), (jnp.ones_like(s),))
            second = jax.jacfwd(jax.jacfwd(field.basis))(s)
            reverse = jax.grad(lambda point: jnp.sum(field.basis(point) * weights))(s)
            explicit_second = jax.jacfwd(field.basis_derivative)(s)
            return (
                value,
                first,
                second,
                field.basis_derivative(s),
                reverse,
                explicit_second,
            )

        value, first, second, explicit, reverse, explicit_second = jax.jit(
            jax.vmap(evaluate)
        )(points)
        references = [
            np.stack([_basis_reference(field, float(s), d) for s in points])
            for d in range(3)
        ]
        for actual, expected in zip((value, first, second), references, strict=True):
            assert_allclose(actual, expected, rtol=3e-11, atol=1e-9)
        assert_allclose(explicit, references[1], rtol=3e-11, atol=1e-9)
        assert_allclose(explicit_second, references[2], rtol=3e-11, atol=1e-9)
        assert_allclose(
            reverse, np.sum(references[1] * weights, axis=(1, 2)), rtol=3e-11, atol=1e-9
        )
    for point in (jnp.array(0), jnp.array(0.19, dtype=jnp.float32)):
        value = jax.jit(field.basis)(point)
        assert value.dtype == jnp.dtype(float)
        assert_allclose(
            value, _basis_reference(field, float(point), 0), rtol=3e-11, atol=1e-9
        )
    empty = FixedBasisStrainParameterization(family=family, components=())
    assert empty.basis(jnp.array(0.3)).shape == (6, 0)
    assert empty.basis_derivative(jnp.array(0.3)).shape == (6, 0)
    jax.clear_caches()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"components": ("kappa_y", "kappa_y")},
        {"components": ("invalid",)},
        {"components": ("kappa_y",), "order": -1},
        {"components": ("kappa_y",), "order": 1.5},
        {"components": ("kappa_y",), "order": True},
        {"components": ("kappa_y",), "order": (1, 2)},
        {"components": ("kappa_y",), "family": "unknown"},
    ],
)
def test_invalid_parameterization_is_rejected(kwargs):
    with pytest.raises((TypeError, ValueError)):
        FixedBasisStrainParameterization(**kwargs)


@pytest.mark.parametrize(
    "family", ["monomial", "legendre", "chebyshev", "fourier", "gaussian", "imq"]
)
def test_fixed_basis_adapter_reuses_existing_prepared_operands(family):
    model = GVS.from_segments([_segment(family=family)], backend="jax")
    legacy = GVS.from_segments([_segment(family=family, legacy=True)], backend="jax")
    for new, old in zip(
        jax.tree.leaves(GVSOperands.from_model(model, block_dim=1)),
        jax.tree.leaves(GVSOperands.from_model(legacy, block_dim=1)),
        strict=True,
    ):
        assert_allclose(new, old, atol=0, rtol=0)
    q = jnp.linspace(-0.03, 0.04, model.num_coordinates)
    assert_allclose(
        model.forward_kinematics(q, 0.17),
        legacy.forward_kinematics(q, 0.17),
        atol=1e-12,
    )


@pytest.mark.parametrize("scaled", [False, True])
@pytest.mark.parametrize("explicit", [False, True])
def test_component_order_is_preserved_through_dynamics_and_gradients(scaled, explicit):
    old = GVS.from_segments(
        [_segment(explicit=explicit)],
        backend="jax",
        scale_rotational_basis_by_length=scaled,
    )
    new = GVS.from_segments(
        [_segment(reversed_components=True, explicit=explicit)],
        backend="jax",
        scale_rotational_basis_by_length=scaled,
    )
    order = jnp.array([0, 3, 4, 1, 2])  # joint, sigma_x, kappa_y
    q = jnp.linspace(-0.02, 0.03, old.num_coordinates)
    qd = jnp.linspace(0.03, -0.01, old.num_velocities)
    assert_allclose(
        new.forward_kinematics(q[order], 0.17),
        old.forward_kinematics(q, 0.17),
        atol=1e-11,
    )
    for name in ("K_full", "D_full"):
        new_matrix = new.active_dof_map.T @ getattr(new, name) @ new.active_dof_map
        old_matrix = old.active_dof_map.T @ getattr(old, name) @ old.active_dof_map
        assert_allclose(
            new_matrix, old_matrix[order[:, None], order[None, :]], atol=1e-12
        )

    state = old.pack_state(q, qd)
    state_order = jnp.concatenate((order, order + q.size))
    direction = jnp.linspace(-0.1, 0.12, state.size)
    cotangent = jnp.linspace(0.08, -0.13, state.size)

    def evaluate(model, y, dy, cot):
        def fn(y):
            return model.forward_dynamics(0.0, y)

        value, tangent = jax.jvp(fn, (y,), (dy,))
        pullback = jax.vjp(fn, y)[1](cot)[0]
        return value, tangent, pullback

    with custom_jvp_mode(False):
        expected = jax.jit(lambda: evaluate(old, state, direction, cotangent))()
    for analytical in (False, True):
        with custom_jvp_mode(analytical):
            actual = jax.jit(
                lambda: evaluate(
                    new,
                    state[state_order],
                    direction[state_order],
                    cotangent[state_order],
                )
            )()
        for value, reference in zip(actual, expected, strict=True):
            assert_allclose(value, reference[state_order], rtol=2e-7, atol=2e-8)
    jax.clear_caches()


def test_grouped_parameters_update_differentiably_and_refresh_preparation():
    model = GVS.from_segments(
        [_segment(), _segment(family="monomial")], backend="jax", max_dof=7
    )
    assert len(model.params.segments) == 2
    segment = model.params.segments[0]
    assert segment.link.length.shape == ()
    assert segment.link.stiffness.shape == (4, 4)
    assert segment.joint.stiffness.shape == (1, 1)
    assert segment.link.cross_section_coefficients.shape == (1,)

    def with_length(length):
        params = eqx.tree_at(
            lambda p: p.segments[0].link.length, model.params, jnp.asarray(length)
        )
        return model.with_params(params)

    updated = with_length(jnp.array(0.24))
    fresh = GVS(updated.params, model.structure, backend="jax")
    assert_allclose(updated.inner_mass_matrices, fresh.inner_mass_matrices)
    q = jnp.linspace(-0.02, 0.03, model.num_coordinates)
    assert_allclose(
        updated.forward_kinematics(q, 0.4), fresh.forward_kinematics(q, 0.4)
    )

    def objective(length):
        return jnp.sum(with_length(length).forward_kinematics_tips(q))

    derivative = jax.jit(jax.grad(objective))(jnp.array(0.2))
    eps = 1e-5
    expected = (objective(0.2 + eps) - objective(0.2 - eps)) / (2 * eps)
    assert_allclose(derivative, expected, rtol=1e-5, atol=1e-8)
    assert abs(float(derivative)) > 0


def test_parameterization_layout_changes_require_reconstruction():
    model = GVS.from_segments([_segment()], backend="jax")
    segment = model.params.segments[0]
    for field in (
        FixedBasisStrainParameterization(components=("sigma_x", "kappa_y"), order=1),
        FixedBasisStrainParameterization(
            family="monomial", components=("kappa_y", "sigma_x"), order=1
        ),
    ):
        params = model.params.replace(
            segments=(segment.replace(strain_parameterization=field),)
        )
        with pytest.raises(ValueError, match="reconstruction"):
            model.with_params(params)


def test_custom_contract_does_not_silently_use_linear_solver():
    class Nonlinear(StrainParameterization):
        @property
        def num_coordinates(self):
            return 1

        @property
        def coordinate_names(self):
            return ("amplitude",)

        def increment(self, s_normalized, q):
            return jnp.zeros(6).at[1].set(s_normalized * q[0] ** 2)

    segment = _segment()
    segment.strain_parameterization = Nonlinear()
    assert_allclose(
        jax.jacfwd(segment.strain_parameterization.increment, argnums=1)(
            0.3, jnp.array([0.2])
        )[1],
        [0.12],
    )
    model = GVS.from_segments([segment], backend="jax")
    assert_allclose(model.strain(jnp.array([0.0, 0.2]), 0.06)[1], 0.012)
    assert jnp.all(jnp.isfinite(model.inertia_matrix(jnp.array([0.2, 0.2]))))


def test_linear_evaluation_does_not_repack_parameters(monkeypatch):
    model = GVS.from_segments([_segment()], backend="jax")

    def forbidden(*args, **kwargs):
        raise AssertionError("Linear state evaluation repacked canonical parameters")

    monkeypatch.setattr(type(model.params), "_pack", forbidden)
    q = jnp.linspace(-0.02, 0.03, model.num_coordinates)
    qd = 0.1 * q
    model.forward_kinematics(q, 0.17).block_until_ready()
    model.forward_dynamics(0.0, model.pack_state(q, qd)).block_until_ready()
    operands = GVSOperands.from_model(model, block_dim=1)
    assert operands.link_basis_z1_values is model.scaled_B_Z1_values


def test_reordered_coordinates_with_a_floating_base():
    canonical_segment = _segment()
    reordered_segment = _segment(reversed_components=True)
    canonical_segment.joint = reordered_segment.joint = JointSpec(type="fixed")
    canonical = GVS.from_segments(
        [canonical_segment], backend="jax", floating_base=True
    )
    reordered = GVS.from_segments(
        [reordered_segment], backend="jax", floating_base=True
    )
    q = (
        jnp.linspace(-0.02, 0.03, canonical.num_coordinates)
        .at[:4]
        .set(jnp.array([0.0, 0.0, 0.0, 1.0]))
    )
    qd = jnp.linspace(-0.01, 0.02, canonical.num_velocities)
    q_order = jnp.array([*range(7), 9, 10, 7, 8])
    qd_order = jnp.array([*range(6), 8, 9, 6, 7])
    expected = canonical.dynamics_terms(q, qd)
    actual = reordered.dynamics_terms(q[q_order], qd[qd_order])
    assert_allclose(
        actual[0], expected[0][qd_order[:, None], qd_order[None, :]], atol=1e-12
    )
    for value, reference in zip(actual[1:], expected[1:], strict=True):
        assert_allclose(value, reference[qd_order], atol=1e-12)


def test_forward_dynamics_parameter_gradient_with_concrete_state():
    """Parameter tracing must retain the derivative boundary even with fixed state."""
    model = GVS.from_segments([_segment()], backend="jax")
    q = jnp.linspace(-0.02, 0.03, model.num_coordinates)
    state = model.pack_state(q, 0.1 * q)

    def objective(density):
        params = eqx.tree_at(
            lambda p: p.segments[0].link.density, model.params, jnp.asarray(density)
        )
        return jnp.sum(model.with_params(params).forward_dynamics(0.0, state))

    results = []
    for analytical in (False, True):
        with custom_jvp_mode(analytical):
            results.append(jax.jit(jax.grad(objective))(jnp.array(1000.0)))
    finite_difference = (objective(1000.01) - objective(999.99)) / 0.02
    assert_allclose(results, finite_difference, rtol=2e-6, atol=1e-9)
    assert abs(float(results[0])) > 0.0
