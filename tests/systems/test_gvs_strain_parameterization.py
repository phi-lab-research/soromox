"""Public strain coordinates, grouped ownership, and fixed-basis execution."""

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
    StrainParameterization,
)

jax.config.update("jax_enable_x64", True)


def _segment(*, family="legendre", explicit=False, order=1):
    field = FixedBasisStrainParameterization(
        family=family, strain_components=("kappa_y", "sigma_x"), order=order
    )
    matrix = np.diag(np.arange(1, field.num_coordinates + 1, dtype=float))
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
        strain_parameterization=field,
        num_gauss_points=5,
    )


def test_linear_value_and_coordinate_metadata():
    field = FixedBasisStrainParameterization(
        strain_components=("kappa_y", "sigma_x"), order=(2, 0)
    )
    assert field.num_coordinates == 4
    assert field.coordinate_names == (
        "kappa_y[0]",
        "kappa_y[1]",
        "kappa_y[2]",
        "sigma_x[0]",
    )
    q = jnp.array([0.1, 0.2, 0.3, 0.4])
    s_normalized = jnp.array(0.3)
    z = 2 * s_normalized - 1
    expected = jnp.array(
        [0.0, q[0] + q[1] * z + q[2] * (3 * z**2 - 1) / 2, 0.0, q[3], 0.0, 0.0]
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
        field.strain_components, field.order, field.widths, strict=True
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
            strain_components=("kappa_z", "sigma_y"),
            order=(max(order - 1, 0), order),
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
    empty = FixedBasisStrainParameterization(family=family, strain_components=())
    assert empty.basis(jnp.array(0.3)).shape == (6, 0)
    assert empty.basis_derivative(jnp.array(0.3)).shape == (6, 0)
    jax.clear_caches()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"strain_components": ("kappa_y", "kappa_y")},
        {"strain_components": ("invalid",)},
        {"strain_components": ("kappa_y",), "order": -1},
        {"strain_components": ("kappa_y",), "order": 1.5},
        {"strain_components": ("kappa_y",), "order": True},
        {"strain_components": ("kappa_y",), "order": (1, 2)},
        {"strain_components": ("kappa_y",), "family": "unknown"},
    ],
)
def test_invalid_parameterization_is_rejected(kwargs):
    with pytest.raises((TypeError, ValueError)):
        FixedBasisStrainParameterization(**kwargs)


@pytest.mark.parametrize("scaled", [False, True])
@pytest.mark.parametrize("explicit", [False, True])
def test_canonical_order_through_dynamics_and_gradients(scaled, explicit):
    model = GVS.from_segments(
        [_segment(explicit=explicit, order=(2, 0))],
        backend="jax",
        scale_rotational_basis_by_length=scaled,
    )
    q = jnp.linspace(-0.02, 0.03, model.num_coordinates)
    v = jnp.linspace(0.03, -0.01, model.num_velocities)
    for name, attr in (("K_full", "stiffness"), ("D_full", "damping")):
        matrix = model.active_dof_map.T @ getattr(model, name) @ model.active_dof_map
        expected = getattr(model.params.segments[0].link, attr)
        assert_allclose(matrix[1:, 1:], expected, atol=1e-12)

    state = model.pack_state(q, v)
    direction = jnp.linspace(-0.1, 0.12, state.size)
    cotangent = jnp.linspace(0.08, -0.13, state.size)

    def evaluate(model, y, dy, cot):
        def fn(y):
            return model.forward_dynamics(0.0, y)

        value, tangent = jax.jvp(fn, (y,), (dy,))
        pullback = jax.vjp(fn, y)[1](cot)[0]
        return value, tangent, pullback

    with custom_jvp_mode(False):
        expected = jax.jit(lambda: evaluate(model, state, direction, cotangent))()
    with custom_jvp_mode(True):
        actual = jax.jit(lambda: evaluate(model, state, direction, cotangent))()
    for value, reference in zip(actual, expected, strict=True):
        assert_allclose(value, reference, rtol=2e-7, atol=2e-8)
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
        FixedBasisStrainParameterization(
            strain_components=("kappa_z", "sigma_x"), order=1
        ),
        FixedBasisStrainParameterization(
            family="monomial", strain_components=("kappa_y", "sigma_x"), order=1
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
    v = 0.1 * q
    model.forward_kinematics(q, 0.17).block_until_ready()
    model.forward_dynamics(0.0, model.pack_state(q, v)).block_until_ready()
    operands = GVSOperands.from_model(model, block_dim=1)
    assert operands.link_basis_z1_values is model.scaled_B_Z1_values


def test_canonical_coordinates_with_a_floating_base():
    segment = _segment(order=(2, 0))
    segment.joint = JointSpec.fixed()
    robot = GVS.from_segments([segment], backend="jax", floating_base=True)
    local = jnp.array([0.02, 0.03, -0.04, 0.05])
    q = robot.pack_configuration(
        local, base_pose=jnp.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    )
    s = 0.12
    expected = jnp.asarray(
        segment.link.reference_strain
    ) + segment.strain_parameterization.increment(s / segment.link.length, local)
    assert_allclose(robot.strain(q, s), expected, atol=1e-12)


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
