from dataclasses import fields

import equinox as eqx
import jax
import numpy as np
import pytest
from jax import Array, vmap
from jax import numpy as jnp
from numpy.testing import assert_allclose
from system_param_builders import (
    articulated_params,
    pcs_params,
    pendulum_params,
    planar_pcs_params,
)

from soromox.actuation import (
    ArticulatedTendonImpedance,
)
from soromox.actuation.friction import CapstanFrictionParams
from soromox.actuation.threadlike.fixed_routing import LinearThreadlikeRoutingParams
from soromox.actuation.threadlike.routing import RoutingSpanParams
from soromox.actuation.threadlike.shortest_path import CircularLumenParams
from soromox.systems import (
    PCS,
    ArticulatedSoftRobotParams,
    PCSParams,
    Pendulum,
    PendulumParams,
    PlanarPCS,
    PlanarPCSParams,
)
from soromox.systems.components import IsotropicMaterialParams, StrandCrossSection
from soromox.systems.components.links import _validate_finite_domain
from soromox.systems.gvs.params import HelicoidalBackboneParams
from soromox.systems.params import (
    BaseSystemParams,
    _as_eager_numpy,
    _validate_finite_array,
)
from soromox.utils.array_math import blk_diag
from soromox.utils.geometry import poses

jax.config.update("jax_enable_x64", True)


class SplitValidationParams(BaseSystemParams):
    """Test parameter whose value validation cannot run on tracers."""

    value: Array

    def validate_structure(self) -> None:
        if self.value.shape != (1,):
            raise ValueError("value must have shape (1,).")

    def validate_values(self) -> None:
        if not bool(jnp.all(self.value > 0.0)):
            raise ValueError("value must be positive.")


class SplitCompatibilityValidationParams(SplitValidationParams):
    """Test parameter with structure-dependent concrete value checks."""

    def validate_structure_compatibility(
        self, structure: tuple[tuple[int, ...], float]
    ) -> None:
        expected_shape, _ = structure
        if self.value.shape != expected_shape:
            raise ValueError("value has an incompatible shape.")

    def validate_value_compatibility(
        self, structure: tuple[tuple[int, ...], float]
    ) -> None:
        _, minimum = structure
        if not bool(jnp.all(self.value >= minimum)):
            raise ValueError("value is below the compatible minimum.")


def _pendulum_params():
    return pendulum_params(
        mass=jnp.array([1.0, 1.2], dtype=jnp.float64),
        moment_inertia=jnp.array([0.1, 0.12], dtype=jnp.float64),
        length=jnp.array([0.5, 0.4], dtype=jnp.float64),
        center_of_mass_length=jnp.array([0.25, 0.2], dtype=jnp.float64),
        gravity=jnp.array([0.0, -9.81], dtype=jnp.float64),
        joint_stiffness=jnp.eye(2, dtype=jnp.float64),
        joint_damping=0.1 * jnp.eye(2, dtype=jnp.float64),
    )


def test_validation_hooks_separate_traced_structure_from_eager_values():
    params = SplitValidationParams(value=jnp.ones((1,), dtype=jnp.float64))

    with pytest.raises(ValueError, match="positive"):
        params.replace(value=-jnp.ones((1,), dtype=jnp.float64))

    @jax.jit
    def traced_replace(value):
        return params.replace(value=value).value

    assert_allclose(traced_replace(-jnp.ones((1,), dtype=jnp.float64)), [-1.0])
    with pytest.raises(ValueError, match="shape"):
        traced_replace(jnp.ones((2,), dtype=jnp.float64))


def test_closed_over_concrete_parameter_validation_is_safe_inside_jit():
    params = SplitValidationParams(value=jnp.ones((1,), dtype=jnp.float64))

    @jax.jit
    def validated_sum(offset):
        params.validate_for_update()
        return jnp.sum(params.value) + offset

    assert_allclose(validated_sum(jnp.array(2.0)), 3.0)


def test_closed_over_concrete_compatibility_validation_is_safe_inside_jit():
    params = SplitCompatibilityValidationParams(value=jnp.ones((1,), dtype=jnp.float64))

    @jax.jit
    def validated_sum(offset):
        params.validate_for_update_against_structure(((1,), 0.0))
        return jnp.sum(params.value) + offset

    assert_allclose(validated_sum(jnp.array(2.0)), 3.0)


def test_closed_over_parameter_structure_validation_remains_active_inside_jit():
    params = SplitValidationParams(value=jnp.ones((1,), dtype=jnp.float64))
    invalid = eqx.tree_at(
        lambda current: current.value,
        params,
        jnp.ones((2,), dtype=jnp.float64),
    )

    @jax.jit
    def validated_sum(offset):
        invalid.validate_for_update()
        return jnp.sum(invalid.value) + offset

    with pytest.raises(ValueError, match="shape"):
        validated_sum(jnp.array(2.0))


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


def _pcs_params(num_segments: int = 2):
    segment_lengths = 0.1 * jnp.ones((num_segments,), dtype=jnp.float64)
    return pcs_params(
        length=segment_lengths,
        radius=0.02 * jnp.ones((num_segments,), dtype=jnp.float64),
        density=1000.0 * jnp.ones((num_segments,), dtype=jnp.float64),
        young_modulus=1e6 * jnp.ones((num_segments,), dtype=jnp.float64),
        shear_modulus=1e5 * jnp.ones((num_segments,), dtype=jnp.float64),
        gravity=jnp.array([0.0, 0.0, -9.81], dtype=jnp.float64),
        damping_matrix=jnp.eye(6 * num_segments, dtype=jnp.float64),
    )


def _planar_pcs_params(num_segments: int = 2):
    segment_lengths = 0.1 * jnp.ones((num_segments,), dtype=jnp.float64)
    return planar_pcs_params(
        length=segment_lengths,
        radius=0.02 * jnp.ones((num_segments,), dtype=jnp.float64),
        density=1000.0 * jnp.ones((num_segments,), dtype=jnp.float64),
        young_modulus=1e6 * jnp.ones((num_segments,), dtype=jnp.float64),
        shear_modulus=1e5 * jnp.ones((num_segments,), dtype=jnp.float64),
        gravity=jnp.array([0.0, -9.81], dtype=jnp.float64),
        damping_matrix=jnp.eye(3 * num_segments, dtype=jnp.float64),
    )


def _expected_spatial_material_damping(
    length: Array, radius: Array, coefficient: Array
) -> Array:
    length = jnp.asarray(length, dtype=jnp.float64)
    radius = jnp.asarray(radius, dtype=jnp.float64)
    coefficient = jnp.asarray(coefficient, dtype=jnp.float64)
    if coefficient.ndim == 0:
        coefficient = jnp.full_like(length, coefficient)
    area = jnp.pi * radius**2
    second_moment = jnp.stack(
        [jnp.pi * radius**4 / 2.0, jnp.pi * radius**4 / 4.0, jnp.pi * radius**4 / 4.0],
        axis=1,
    )
    damping_diag = jnp.stack(
        [
            second_moment[:, 0],
            3.0 * second_moment[:, 1],
            3.0 * second_moment[:, 2],
            3.0 * area,
            area,
            area,
        ],
        axis=1,
    )
    return blk_diag(
        vmap(jnp.diag)(length[:, None] * coefficient[:, None] * damping_diag)
    )


def _expected_planar_material_damping(
    length: Array, radius: Array, coefficient: Array
) -> Array:
    length = jnp.asarray(length, dtype=jnp.float64)
    radius = jnp.asarray(radius, dtype=jnp.float64)
    coefficient = jnp.asarray(coefficient, dtype=jnp.float64)
    if coefficient.ndim == 0:
        coefficient = jnp.full_like(length, coefficient)
    area = jnp.pi * radius**2
    second_moment = jnp.pi * radius**4 / 4.0
    damping_diag = jnp.stack([3.0 * second_moment, 3.0 * area, area], axis=1)
    return blk_diag(
        vmap(jnp.diag)(length[:, None] * coefficient[:, None] * damping_diag)
    )


def _constructor_kwargs_without_environment(params):
    return {
        field.name: getattr(params, field.name)
        for field in fields(params)
        if field.name != "gravity"
    }


def _articulated_params():
    return articulated_params(
        joint_screw=jnp.array([[0.0, 0.0, 1.0, 0.0, 0.0, 0.0]]),
        tip_position=jnp.array([[0.5, 0.0, 0.0]]),
        center_of_mass_position=jnp.array([[0.25, 0.0, 0.0]]),
        mass=jnp.array([1.0]),
        center_of_mass_inertia=jnp.eye(3)[None, :, :],
        gravity=jnp.zeros(3),
    )


@pytest.mark.parametrize(
    ("params_type", "source", "expected_gravity"),
    [
        (
            PlanarPCSParams,
            _planar_pcs_params,
            jnp.array([0.0, -9.81]),
        ),
        (
            PendulumParams,
            _pendulum_params,
            jnp.array([0.0, -9.81]),
        ),
        (
            PCSParams,
            _pcs_params,
            jnp.array([0.0, 0.0, -9.81]),
        ),
        (
            ArticulatedSoftRobotParams,
            _articulated_params,
            jnp.array([0.0, 0.0, -9.81]),
        ),
    ],
)
def test_soft_robot_params_materialize_upright_environment_defaults(
    params_type, source, expected_gravity
):
    params = params_type(**_constructor_kwargs_without_environment(source()))

    assert not hasattr(params, "base_pose")
    assert_allclose(params.gravity, expected_gravity)


@pytest.mark.parametrize(
    ("mounting", "expected_direction"),
    [
        ("horizontal", jnp.array([1.0, 0.0])),
        ("upright", jnp.array([0.0, 1.0])),
        ("hanging", jnp.array([0.0, -1.0])),
    ],
)
def test_planar_mounting_constructors_map_local_x_to_world_direction(
    mounting, expected_direction
):
    pose = poses.planar_mounting_pose(mounting, jnp.array([1.0, 2.0]))
    transform = poses.planar_pose_to_transform(pose)

    assert_allclose(
        transform[:2, :2] @ jnp.array([1.0, 0.0]),
        expected_direction,
        atol=1e-12,
    )
    assert_allclose(pose[1:], jnp.array([1.0, 2.0]))


@pytest.mark.parametrize(
    ("mounting", "expected_direction"),
    [
        ("horizontal", jnp.array([1.0, 0.0, 0.0])),
        ("upright", jnp.array([0.0, 0.0, 1.0])),
        ("hanging", jnp.array([0.0, 0.0, -1.0])),
    ],
)
def test_spatial_mounting_constructors_map_local_x_to_world_direction(
    mounting, expected_direction
):
    pose = poses.spatial_mounting_pose(mounting, jnp.array([1.0, 2.0, 3.0]))
    transform = poses.quaternion_pose_to_transform(pose)

    assert_allclose(
        transform[:3, :3] @ jnp.array([1.0, 0.0, 0.0]),
        expected_direction,
        atol=1e-12,
    )
    assert_allclose(pose[4:], jnp.array([1.0, 2.0, 3.0]))


def test_environment_defaults_can_be_overridden_and_restored():
    custom_pose = jnp.array([0.25, 1.0, 2.0])
    custom_gravity = jnp.array([1.0, -2.0])
    params = PlanarPCSParams(
        **_constructor_kwargs_without_environment(_planar_pcs_params()),
        gravity=custom_gravity,
    )
    assert not hasattr(params, "base_pose")
    assert_allclose(params.gravity, custom_gravity)

    restored = params.replace(gravity=None)
    assert_allclose(restored.gravity, jnp.array([0.0, -9.81]))

    robot = Pendulum(params=_pendulum_params(), base_pose=custom_pose)
    updated_robot = robot.update_params(gravity=None)
    assert_allclose(updated_robot.fixed_base_pose, custom_pose)
    assert_allclose(updated_robot.params.gravity, jnp.array([0.0, -9.81]))

    with pytest.raises(KeyError, match="base_pose"):
        robot.update_params(base_pose=jnp.zeros(3))


def test_params_are_pytrees_and_replace_is_immutable():
    params = _pcs_params()
    leaves = jax.tree.leaves(params)

    assert any(leaf.shape == (2,) for leaf in leaves)

    updated = params.replace(link=params.link.replace(length=2.0 * params.link.length))
    assert_allclose(params.link.length, jnp.array([0.1, 0.1]))
    assert_allclose(updated.link.length, jnp.array([0.2, 0.2]))

    with pytest.raises(KeyError, match="Unknown parameter field"):
        params.replace(not_a_field=jnp.array([1.0]))
    with pytest.raises(KeyError, match="segment_lengths"):
        params.replace(segment_lengths=jnp.array([0.1, 0.1]))


def test_system_update_rejects_static_shape_changes():
    robot = PCS(params=_pcs_params(num_segments=2))

    updated = robot.update_link_params(length=jnp.array([0.12, 0.13]))
    assert_allclose(updated.segment_length, jnp.array([0.12, 0.13]))
    assert_allclose(robot.segment_length, jnp.array([0.1, 0.1]))

    with pytest.raises(ValueError, match="shape"):
        robot.update_link_params(length=jnp.array([0.1, 0.1, 0.1]))
    with pytest.raises(ValueError, match="cross-section|coefficients"):
        robot.update_link_params(
            cross_section=robot.params.link.cross_section.replace(
                coefficients=jnp.array([[0.03]])
            )
        )

    with pytest.raises(KeyError, match="Unknown parameter field"):
        robot.update_params(unknown=jnp.array([0.0]))


def test_canonical_link_damping_updates_without_material_duplication():
    params = _pcs_params(num_segments=2)
    robot = PCS(params=params)
    expected = blk_diag(params.link.damping)
    assert_allclose(robot.D_full, expected)

    updated = robot.update_link_params(damping=2.0 * params.link.damping)
    assert_allclose(updated.D_full, 2.0 * expected)
    assert not hasattr(updated.params, "material_damping_coefficient")
    assert not hasattr(updated.params, "damping_matrix")


def test_planar_robot_validates_fixed_base_pose_shape():
    params = planar_pcs_params(
        length=jnp.array([0.1], dtype=jnp.float64),
        radius=jnp.array([0.02], dtype=jnp.float64),
        density=jnp.array([1000.0], dtype=jnp.float64),
        young_modulus=jnp.array([1e6], dtype=jnp.float64),
        shear_modulus=jnp.array([1e5], dtype=jnp.float64),
        damping_matrix=jnp.eye(3, dtype=jnp.float64),
        gravity=jnp.array([0.0, -9.81], dtype=jnp.float64),
    )

    with pytest.raises(ValueError, match="base_pose"):
        PlanarPCS(params=params, base_pose=jnp.array([0.0], dtype=jnp.float64))


def test_spatial_params_validate_base_pose_quaternion_norm():
    with pytest.raises(ValueError, match="quaternion"):
        PCS(
            params=_pcs_params(),
            base_pose=jnp.array([0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0], dtype=jnp.float64),
        )


def test_planar_params_validate_base_pose_finite_values():
    planar = planar_pcs_params(
        length=jnp.array([0.1], dtype=jnp.float64),
        radius=jnp.array([0.02], dtype=jnp.float64),
        density=jnp.array([1000.0], dtype=jnp.float64),
        young_modulus=jnp.array([1e6], dtype=jnp.float64),
        shear_modulus=jnp.array([1e5], dtype=jnp.float64),
        damping_matrix=jnp.eye(3, dtype=jnp.float64),
        gravity=jnp.array([0.0, -9.81], dtype=jnp.float64),
    )
    with pytest.raises(ValueError, match="finite"):
        PlanarPCS(
            params=planar,
            base_pose=jnp.array([jnp.nan, 1.0, 2.0], dtype=jnp.float64),
        )


def test_articulated_tendon_impedance_stores_per_tendon_mechanics():
    impedance = ArticulatedTendonImpedance.from_routing(
        jnp.array([[1.0, 0.0], [1.0, 1.0], [1.0, -1.0]]),
        stiffness=jnp.array([10.0, 20.0, 30.0], dtype=jnp.float64),
        damping=jnp.array([0.1, 0.2, 0.3], dtype=jnp.float64),
        coordinate_offset=jnp.array([0.0, -0.01, 0.02], dtype=jnp.float64),
    )
    params = impedance.params

    updated = params.replace(damping=params.damping + 1.0)
    assert_allclose(params.damping, jnp.array([0.1, 0.2, 0.3]))
    assert_allclose(updated.damping, jnp.array([1.1, 1.2, 1.3]))

    with pytest.raises(ValueError, match="damping"):
        params.replace(damping=jnp.array([0.0, 0.0]))


def test_removed_plural_typed_param_names_fail():
    valid_pcs_params = _pcs_params(num_segments=1)
    with pytest.raises(TypeError, match="segment_lengths"):
        PCSParams(
            segment_lengths=jnp.array([0.1], dtype=jnp.float64),
            link=valid_pcs_params.link,
            gravity=valid_pcs_params.gravity,
        )

    pendulum_kwargs = {
        "mass": jnp.array([1.0], dtype=jnp.float64),
        "moment_inertia": jnp.array([0.1], dtype=jnp.float64),
        "gravity": jnp.array([0.0, -9.81], dtype=jnp.float64),
        "joint_stiffness": jnp.zeros((1, 1), dtype=jnp.float64),
        "joint_damping": jnp.zeros((1, 1), dtype=jnp.float64),
        "radius": jnp.array([0.02], dtype=jnp.float64),
    }
    with pytest.raises(TypeError, match="link_lengths"):
        PendulumParams(
            link_lengths=jnp.array([0.5], dtype=jnp.float64),
            center_of_mass_length=jnp.array([0.25], dtype=jnp.float64),
            joint_rest_configuration=jnp.zeros((1,), dtype=jnp.float64),
            **pendulum_kwargs,
        )
    with pytest.raises(TypeError, match="center_of_mass_lengths"):
        PendulumParams(
            length=jnp.array([0.5], dtype=jnp.float64),
            center_of_mass_lengths=jnp.array([0.25], dtype=jnp.float64),
            joint_rest_configuration=jnp.zeros((1,), dtype=jnp.float64),
            **pendulum_kwargs,
        )
    with pytest.raises(TypeError, match="joint_stiffness_reference"):
        PendulumParams(
            length=jnp.array([0.5], dtype=jnp.float64),
            center_of_mass_length=jnp.array([0.25], dtype=jnp.float64),
            joint_stiffness_reference=jnp.zeros((1,), dtype=jnp.float64),
            **pendulum_kwargs,
        )

    articulated_kwargs = {
        "parent_to_joint_transform": jnp.eye(4, dtype=jnp.float64)[None, :, :],
        "tip_position": jnp.array([[0.5, 0.0, 0.0]], dtype=jnp.float64),
        "center_of_mass_position": jnp.array([[0.25, 0.0, 0.0]], dtype=jnp.float64),
        "mass": jnp.array([1.0], dtype=jnp.float64),
        "center_of_mass_inertia": jnp.eye(3, dtype=jnp.float64)[None, :, :],
        "gravity": jnp.array([0.0, 0.0, -9.81], dtype=jnp.float64),
        "joint_stiffness": jnp.zeros((1, 1), dtype=jnp.float64),
        "joint_damping": jnp.zeros((1, 1), dtype=jnp.float64),
        "joint_rest_configuration": jnp.zeros((1,), dtype=jnp.float64),
        "radius": jnp.array([0.02], dtype=jnp.float64),
    }
    with pytest.raises(TypeError, match="joint_screws"):
        ArticulatedSoftRobotParams(
            joint_screws=jnp.array([[0.0, 0.0, 1.0, 0.0, 0.0, 0.0]]),
            **articulated_kwargs,
        )

    pendulum_params_new = PendulumParams(
        length=jnp.array([0.5], dtype=jnp.float64),
        center_of_mass_length=jnp.array([0.25], dtype=jnp.float64),
        joint_rest_configuration=jnp.zeros((1,), dtype=jnp.float64),
        **pendulum_kwargs,
    )
    with pytest.raises(KeyError, match="link_lengths"):
        pendulum_params_new.replace(link_lengths=jnp.array([0.5]))
    with pytest.raises(KeyError, match="joint_stiffness_reference"):
        pendulum_params_new.replace(joint_stiffness_reference=jnp.zeros((1,)))

    articulated_params_new = ArticulatedSoftRobotParams(
        joint_screw=jnp.array([[0.0, 0.0, 1.0, 0.0, 0.0, 0.0]]),
        **articulated_kwargs,
    )
    with pytest.raises(KeyError, match="joint_screws"):
        articulated_params_new.replace(
            joint_screws=jnp.array([[0.0, 0.0, 1.0, 0.0, 0.0, 0.0]])
        )
