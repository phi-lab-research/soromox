"""Eager validation preserves input precision and transformed parameter updates."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from soromox.actuation.friction import CapstanFrictionParams
from soromox.actuation.joint import _validate_tendon_routing_values
from soromox.actuation.threadlike.fixed_routing import LinearThreadlikeRoutingParams
from soromox.actuation.threadlike.routing import RoutingSpanParams
from soromox.actuation.threadlike.shortest_path import CircularLumenParams
from soromox.systems.components import IsotropicMaterialParams, StrandCrossSection
from soromox.systems.components.links import _validate_finite_domain
from soromox.systems.gvs.params import HelicoidalBackboneParams
from soromox.systems.params import _as_eager_numpy, _validate_finite_array


@pytest.mark.parametrize("x64", [False, True])
@pytest.mark.parametrize(
    "value",
    [
        1.25,
        [1.25, 2.5],
        [1, 2],
        np.array([1.25], dtype=np.float32),
        np.array([1.25], dtype=np.float64),
        True,
        1 + 2j,
        np.array([2**33], dtype=np.int64),
        np.float32(1.25),
        [np.float32(1.25), 2.5],
    ],
)
def test_host_validation_matches_jax_input_dtype(x64, value):
    """Preserve JAX normalization for Python, NumPy and device inputs.

    Args:
        x64: Whether JAX permits 64-bit values.
        value: Concrete input with an implicit or explicit dtype.

    Returns:
        None. Verifies dtype, values, device ownership and lack of mutation.
    """
    with jax.enable_x64(x64):
        expected = jnp.asarray(value)
        for supplied in (value, expected):
            actual = _as_eager_numpy(supplied)
            assert actual.dtype == expected.dtype
            np.testing.assert_array_equal(actual, expected)
        before = np.array(expected)
        device = expected.device
        returned = _validate_finite_array("value", expected, expected.shape)
        assert isinstance(returned, jax.Array)
        assert returned.device == device
        assert returned.dtype == expected.dtype
        np.testing.assert_array_equal(expected, before)


@pytest.mark.parametrize("x64", [False, True])
def test_raw_inputs_are_validated_at_jax_precision(x64):
    """Check values whose acceptance changes after JAX's float32 rounding.

    Args:
        x64: Whether JAX permits 64-bit values.

    Returns:
        None. Checks overflow, underflow and a Poisson-ratio boundary.
    """
    with jax.enable_x64(x64):
        for raw in (1e-300, 1e300):
            expected = jnp.asarray(raw)
            valid = bool(jnp.isfinite(expected) & (expected > 0))
            if valid:
                _validate_finite_domain("value", raw, strictly_positive=True)
            else:
                with pytest.raises(ValueError):
                    _validate_finite_domain("value", raw, strictly_positive=True)
        poisson = 0.5 - 1e-10
        if x64:
            IsotropicMaterialParams(young_modulus=1.0, poisson_ratio=poisson)
        else:
            with pytest.raises(ValueError, match="poisson_ratio"):
                IsotropicMaterialParams(young_modulus=1.0, poisson_ratio=poisson)


def _updated_field(kind, x):
    """Construct and replace a dynamic parameter through the public API.

    Args:
        kind: Parameter family to exercise.
        x: Scalar JAX value, concrete or traced.

    Returns:
        Scalar depending on both construction and replacement inputs.
    """
    if kind == "material":
        p = IsotropicMaterialParams(
            young_modulus=x, poisson_ratio=jnp.asarray(0.25, dtype=x.dtype)
        )
        return p.replace(young_modulus=2 * x)._resolved_shear_modulus()
    if kind == "backbone":
        p = HelicoidalBackboneParams(jnp.ones(6) * x, jnp.ones(6) * x, x)
        return p.replace(damping_time_constant=2 * x).damping_time_constant
    if kind == "strand":
        p = StrandCrossSection.circular(x)
        return p.replace(outer_dimensions=jnp.array([2 * x])).outer_dimensions[0]
    if kind == "lumen":
        p = CircularLumenParams(jnp.array([x]))
        return p.replace(inner_radius=jnp.array([2 * x])).inner_radius[0]
    if kind == "friction":
        p = CapstanFrictionParams(x)
        return p.replace(coefficient=2 * x).coefficient
    offsets = jnp.stack([jnp.zeros_like(x), x, jnp.zeros_like(x)])[None, :]
    if kind == "span":
        p = RoutingSpanParams(offsets, offsets, (0,), (0,), (0,))
        return p.replace(end_offset=2 * offsets).end_offset[0, 1]
    p = LinearThreadlikeRoutingParams(offsets, offsets, (0,), (0,))
    return p.replace(slope=2 * offsets).slope[0, 1]


@pytest.mark.parametrize(
    "kind", ["material", "backbone", "strand", "lumen", "friction", "span", "linear"]
)
@pytest.mark.parametrize("x64", [False, True])
def test_construction_and_replace_under_jit_autodiff_and_vmap(kind, x64):
    """Preserve dynamic leaves through JIT, forward/reverse AD and batching.

    Args:
        kind: Parameter family whose eager checks were changed.
        x64: Whether JAX permits 64-bit values.

    Returns:
        None. Checks analytic derivatives, reused tracing, values and dtype.
    """
    with jax.enable_x64(x64):
        dtype = jnp.float64 if x64 else jnp.float32
        trace_count = []

        def objective(x):
            """Evaluate a nonlinear function of the updated parameter.

            Args:
                x: Positive scalar construction and replacement input.

            Returns:
                Squared updated value, with an analytic derivative.
            """
            trace_count.append(None)
            return _updated_field(kind, x) ** 2

        compiled = jax.jit(objective)
        scale = 0.8 if kind == "material" else 2.0
        for number in (1.0, 2.0):
            x = jnp.asarray(number, dtype=dtype)
            value = compiled(x)
            assert value.dtype == dtype
            np.testing.assert_allclose(value, (scale * number) ** 2, rtol=1e-6)
        assert len(trace_count) == 1
        x = jnp.asarray(1.5, dtype=dtype)
        for derivative in (
            jax.jacfwd(objective),
            jax.jacrev(objective),
            jax.jit(jax.grad(objective)),
        ):
            np.testing.assert_allclose(derivative(x), 2 * scale**2 * 1.5, rtol=1e-6)
        np.testing.assert_allclose(
            jax.jit(jax.vmap(objective))(jnp.array([1.0, 2.0], dtype=dtype)),
            scale**2 * np.array([1.0, 4.0]),
            rtol=1e-6,
        )


@pytest.mark.parametrize("value", [np.nan, np.inf, -1.0])
def test_invalid_concrete_values_still_raise(value):
    """Reject nonphysical concrete parameters before model use.

    Args:
        value: Nonfinite or negative parameter.

    Returns:
        None. Verifies representative material, friction and lumen errors.
    """
    for build in (
        lambda: IsotropicMaterialParams(young_modulus=value, poisson_ratio=0.25),
        lambda: CapstanFrictionParams(jnp.asarray(value)),
        lambda: CircularLumenParams(jnp.array([value])),
    ):
        with pytest.raises(ValueError):
            build()


def test_traced_structure_checks_and_eager_only_value_contract():
    """Keep shape validation active while traced value checks remain deferred.

    Returns:
        None. Checks malformed traced shapes and the existing value-check policy.
    """
    with pytest.raises(ValueError, match="scalar or one-dimensional"):
        jax.jit(lambda x: IsotropicMaterialParams(young_modulus=x, poisson_ratio=0.25))(
            jnp.ones((2, 2))
        )
    with pytest.raises(ValueError):
        CapstanFrictionParams(jnp.array(-1.0))
    # The same contract as before: transformed updates validate structure only.
    traced = jax.jit(lambda x: CapstanFrictionParams(x).coefficient)
    np.testing.assert_array_equal(traced(jnp.array(-1.0)), -1.0)


def test_articulated_routing_rank_and_contiguous_support():
    """Preserve rank rejection and the prohibition on skipped joints.

    Returns:
        None. Checks accepted, rank-deficient and noncontiguous routes.
    """
    _validate_tendon_routing_values(
        jnp.array([[1.0, 1.0, 0.0], [1.0, 2.0, 0.0]]), 3, "routing"
    )
    with pytest.raises(ValueError, match="full row rank"):
        _validate_tendon_routing_values(jnp.ones((2, 3)), 3, "routing")
    with pytest.raises(ValueError, match="skip joints"):
        _validate_tendon_routing_values(jnp.array([[1.0, 0.0, 1.0]]), 3, "routing")


@pytest.mark.parametrize("dtype", [jnp.float16, jnp.bfloat16, jnp.float32, jnp.float64])
def test_existing_array_dtype_and_finiteness(dtype):
    """Accept supported floating dtypes without mutating their storage.

    Args:
        dtype: Explicit JAX floating dtype, including bfloat16.

    Returns:
        None. Checks concrete finite and invalid inputs at the supplied dtype.
    """
    with jax.enable_x64(True):
        values = jnp.array([1.0, 2.0], dtype=dtype)
        host = _as_eager_numpy(values)
        assert host.dtype == values.dtype
        _validate_finite_domain("value", values, strictly_positive=True)
        from soromox.systems.components.links import _validate_symmetric

        _validate_symmetric("matrix", jnp.eye(2, dtype=dtype))
        with pytest.raises(ValueError, match="symmetric"):
            _validate_symmetric(
                "matrix", jnp.array([[1.0, 0.5], [0.0, 1.0]], dtype=dtype)
            )
        with pytest.raises(ValueError):
            _validate_finite_domain("value", jnp.array([jnp.inf], dtype=dtype))


@pytest.mark.parametrize("x64", [False, True])
def test_symmetry_tolerances_match_jax(x64):
    """Compare symmetry decisions around the original allclose tolerance.

    Args:
        x64: Whether JAX permits 64-bit values.

    Returns:
        None. Preserves accepted/rejected matrices near both tolerance terms.
    """
    from soromox.systems.components.links import _validate_symmetric

    with jax.enable_x64(x64):
        dtype = np.float64 if x64 else np.float32
        for reference in (0.0, 1.0, 1e6):
            tolerance = dtype(1e-8 + 1e-5 * reference)
            for factor in (0.5, 0.999, 1.001, 2.0):
                value = jnp.array(
                    [[1.0, reference], [reference + factor * tolerance, 1.0]],
                    dtype=dtype,
                )
                expected = bool(jnp.allclose(value, value.T))
                if expected:
                    _validate_symmetric("matrix", value)
                else:
                    with pytest.raises(ValueError, match="symmetric"):
                        _validate_symmetric("matrix", value)


@pytest.mark.parametrize("x64", [False, True])
def test_host_integer_overflow_matches_jax(x64):
    """Preserve JAX's handling of a Python integer outside the default range.

    Args:
        x64: Whether JAX permits 64-bit values.

    Returns:
        None. Checks the normalized integer or the same overflow exception.
    """
    with jax.enable_x64(x64):
        value = 2**33
        if x64:
            np.testing.assert_array_equal(_as_eager_numpy(value), jnp.asarray(value))
        else:
            with pytest.raises(OverflowError):
                jnp.asarray(value)
            with pytest.raises(OverflowError):
                _as_eager_numpy(value)


def test_existing_array_follows_jax_when_x64_is_disabled():
    """Handle an array created before a change to the X64 setting.

    Returns:
        None. Checks the validation view's dtype without changing the input.
    """
    with jax.enable_x64(True):
        value = jnp.array([0.5 - 1e-10], dtype=jnp.float64)
    with jax.enable_x64(False):
        expected = jnp.asarray(value)
        actual = _as_eager_numpy(value)
        assert actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual, expected)
        assert value.dtype == np.float64
