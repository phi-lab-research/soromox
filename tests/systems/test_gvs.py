import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as onp
import pytest
from jax import Array, jacfwd, jacrev, jvp
from numpy.testing import assert_allclose
from scipy.integrate import solve_ivp
from system_param_builders import (
    gvs_params_from_segments,
    spatial_base_pose,
)

from soromox import custom_jvp_mode
from soromox.actuation import (
    CoordinateImpedance,
    ThreadlikeActuator,
    ThreadlikeFriction,
    ThreadlikeImpedance,
    ThreadlikeRouting,
)
from soromox.execution import GVSBackendParams
from soromox.execution.warp.gvs.operands import (
    GVSKinematicsOperands,
    GVSOperands,
)
from soromox.systems import (
    GVS,
    PCS,
    CrossSectionGeometry,
    FixedBasisStrainParameterization,
    GaussianPulseStrainParameterization,
    GVSSegment,
    IsotropicMaterial,
    IsotropicMaterialParams,
    JointSpec,
    LinearProfile,
    LinkSpec,
    PCSStructure,
    SectionalLinearMaterial,
    SigmoidStrainParameterization,
    StrainParameterization,
    SumStrainParameterization,
)
from soromox.systems.components.inertia import spatial_inertia
from soromox.systems.gvs import _kinematics, _magnus, _sampling
from soromox.systems.gvs.construction import (
    _strain_basis_at_points,
    material_operators_from_params,
)
from soromox.utils.lie_algebra import se3
from soromox.utils.tolerance import Tolerance

jax.config.update("jax_enable_x64", True)

TIP_RTOL = 1e-6
TIP_ATOL = 1e-8
RTOL = Tolerance.rtol()
ATOL = Tolerance.atol()
NUM_RANDOM_SAMPLES = 5


def _updated_gvs_params(robot: GVS):
    return robot.params.replace(
        gravity=robot.params.gravity.at[2].set(-9.7),
        segments=tuple(
            segment.replace(
                link=segment.link.replace(
                    length=1.02 * segment.link.length,
                    density=1.01 * segment.link.density,
                    reference_strain=segment.link.reference_strain.at[1].add(1e-3),
                    cross_section_coefficients=1.01
                    * segment.link.cross_section_coefficients,
                    stiffness=1.03 * segment.link.stiffness,
                    damping=segment.link.damping
                    + 1e-4 * jnp.eye(segment.link.damping.shape[0]),
                ),
                joint=segment.joint.replace(
                    stiffness=segment.joint.stiffness
                    + 1e-4 * jnp.eye(segment.joint.stiffness.shape[0]),
                    damping=segment.joint.damping
                    + 1e-4 * jnp.eye(segment.joint.damping.shape[0]),
                ),
            )
            for segment in robot.params.segments
        ),
    )


def _gvs_runtime_summary(robot: GVS):
    return jnp.concatenate(
        [
            robot.fixed_base_pose,
            robot.g,
            robot.segment_lengths,
            robot.mass_matrices.reshape(-1),
            robot.K_full.reshape(-1),
            robot.D_full.reshape(-1),
        ]
    )


def _array_signature(tree):
    """Describe array properties that affect JAX compilation reuse.

    Args:
        tree: Model or parameter PyTree to inspect.

    Returns:
        Shapes, dtypes, and weak-type flags for array leaves in tree order.
    """
    return tuple(
        (leaf.shape, leaf.dtype, leaf.weak_type)
        for leaf in jax.tree.leaves(tree)
        if isinstance(leaf, Array)
    )


def build_matched_gvs_pcs(
    num_segments: int = 1,
    n_gauss: int = 5,
    material_damping_coefficient: float = 0.0,
) -> tuple[GVS, PCS]:
    """
    Build a GVS model with constant-strain basis (monomial order 0) and fixed joints
    and a PCS model with the same physical parameters, so their predictions match.

    Both models consume the same world-frame gravitational acceleration vector.
    """
    # Physical parameters (kept simple, identical for each segment)
    Ls = 0.2 * jnp.ones((num_segments,))
    rs = 0.02 * jnp.ones((num_segments,))
    rhos = 1000.0 * jnp.ones((num_segments,))
    E = 1e6 * jnp.ones((num_segments,))
    nu = 0.5 * jnp.ones((num_segments,))
    # Match PCS shear modulus to GVS relation: G = E / (2(1+nu))
    Gpcs = (E / (2 * (1.0 + nu))).reshape(num_segments)

    # GVS definition: constant strain along each link, all 6 strain components enabled
    segments = [
        GVSSegment(
            link=LinkSpec.circular(
                young_modulus=float(E[i]),
                shear_modulus=float(Gpcs[i]),
                density=float(rhos[i]),
                material_damping_coefficient=material_damping_coefficient,
                length=float(Ls[i]),
                radius=float(rs[i]),
                reference_strain=[0, 0, 0, 1, 0, 0],
            ),
            joint=JointSpec(type="fixed"),
            strain_parameterization=FixedBasisStrainParameterization(
                family="monomial",
                components=(
                    "kappa_x",
                    "kappa_y",
                    "kappa_z",
                    "sigma_x",
                    "sigma_y",
                    "sigma_z",
                ),
                order=0,
            ),
            num_gauss_points=n_gauss,
        )
        for i in range(num_segments)
    ]

    # Gravity: pick physically consistent vectors as per note
    g = jnp.array([0.0, 0.0, -9.81])

    # initialize the GVS model
    gvs_params, gvs_structure = gvs_params_from_segments(segments, gravity=g)
    robot_gvs = GVS(
        params=gvs_params,
        structure=gvs_structure,
        base_pose=spatial_base_pose(),
    )

    # PCS definition through the same shared link specifications. This exercises
    # the common isotropic-material mapping rather than an explicit matrix path.
    robot_pcs = PCS.from_links(
        [segment.link for segment in segments],
        base_pose=spatial_base_pose(),
        gravity=g,
        structure=PCSStructure(
            num_gauss_points=n_gauss,
            strain_selector=jnp.ones((6 * num_segments,), dtype=bool),
        ),
    )

    return robot_gvs, robot_pcs


def test_gvs_parameter_updates_are_immutable_and_refresh_eager_runtime_arrays():
    robot, _ = build_matched_gvs_pcs()
    updated_params = _updated_gvs_params(robot)
    before = _gvs_runtime_summary(robot)

    updated = robot.with_params(updated_params)

    assert_allclose(_gvs_runtime_summary(robot), before)
    assert not jnp.allclose(_gvs_runtime_summary(updated), before)
    assert _array_signature(updated) == _array_signature(robot)


def test_gvs_same_structure_parameter_updates_compile_once():
    robot, _ = build_matched_gvs_pcs()
    params = robot.params
    updated_params = _updated_gvs_params(robot)
    trace_count = {"value": 0}

    @eqx.filter_jit
    def compiled_summary(current_params):
        trace_count["value"] += 1
        return _gvs_runtime_summary(robot.with_params(current_params))

    baseline = compiled_summary(params)
    actual = compiled_summary(updated_params)

    assert trace_count["value"] == 1
    assert not jnp.allclose(actual, baseline)
    assert_allclose(actual, _gvs_runtime_summary(robot.with_params(updated_params)))


def test_gvs_compiled_partial_base_pose_updates_match_eager_forces():
    robot, _ = build_matched_gvs_pcs()
    q = jnp.linspace(-0.02, 0.02, robot.num_internal_dofs)
    sqrt_half = jnp.sqrt(jnp.asarray(0.5, dtype=jnp.float64))
    base_poses = (
        robot.fixed_base_pose,
        jnp.array([0.0, sqrt_half, 0.0, sqrt_half, 0.01, -0.02, 0.03]),
    )
    trace_count = {"value": 0}

    @eqx.filter_jit
    def compiled_force(base_pose, configuration):
        trace_count["value"] += 1
        return robot.with_fixed_base_pose(base_pose).potential_force(configuration)

    actual = tuple(compiled_force(base_pose, q) for base_pose in base_poses)
    expected = tuple(
        robot.with_fixed_base_pose(base_pose).potential_force(q)
        for base_pose in base_poses
    )

    assert trace_count["value"] == 1
    for compiled, eager in zip(actual, expected, strict=True):
        assert_allclose(compiled, eager)
    assert not jnp.allclose(actual[0], actual[1])


def test_gvs_compiled_fixed_base_pose_kinematics_gradients_do_not_retrace():
    robot, _ = build_matched_gvs_pcs()
    q = jnp.linspace(-0.02, 0.02, robot.num_internal_dofs)
    target = jnp.array([0.07, -0.03, 0.24], dtype=jnp.float64)
    sqrt_half = jnp.sqrt(jnp.asarray(0.5, dtype=jnp.float64))
    base_poses = (
        robot.fixed_base_pose,
        jnp.array([0.0, sqrt_half, 0.0, sqrt_half, 0.01, -0.02, 0.03]),
    )
    trace_count = {"value": 0}

    def tip_loss(base_pose, *, public: bool):
        candidate = robot.with_fixed_base_pose(base_pose)
        if public:
            tip_pose = candidate.forward_kinematics(q, candidate.length)
        else:
            tip_pose = candidate._absolute_forward_kinematics(q, candidate.length)
        return jnp.sum((tip_pose[:3, 3] - target) ** 2)

    @eqx.filter_jit
    def compiled_value_and_grad(base_pose):
        trace_count["value"] += 1
        return jax.value_and_grad(lambda pose: tip_loss(pose, public=True))(base_pose)

    actual = tuple(compiled_value_and_grad(base_pose) for base_pose in base_poses)
    expected = tuple(
        jax.value_and_grad(lambda pose: tip_loss(pose, public=False))(base_pose)
        for base_pose in base_poses
    )

    assert trace_count["value"] == 1
    for (value, gradient), (expected_value, expected_gradient) in zip(
        actual, expected, strict=True
    ):
        assert_allclose(value, expected_value, rtol=1e-10, atol=1e-12)
        assert_allclose(gradient, expected_gradient, rtol=1e-9, atol=1e-11)
        assert jnp.all(jnp.isfinite(gradient))
        assert jnp.any(jnp.abs(gradient) > 1e-12)


def test_gvs_closed_over_complete_params_validate_inside_compiled_evaluation():
    robot, _ = build_matched_gvs_pcs()
    q = jnp.linspace(-0.02, 0.02, robot.num_internal_dofs)

    @eqx.filter_jit
    def compiled_force(configuration):
        return robot.with_params(robot.params).potential_force(configuration)

    assert_allclose(
        compiled_force(q),
        robot.with_params(robot.params).potential_force(q),
    )


def test_gvs_compiled_partial_update_rejects_base_pose_shape_change():
    robot, _ = build_matched_gvs_pcs()

    @eqx.filter_jit
    def compiled_base_pose(base_pose):
        return robot.with_fixed_base_pose(base_pose).fixed_base_pose

    with pytest.raises(ValueError, match="pose must have shape"):
        compiled_base_pose(jnp.ones((6,), dtype=jnp.float64))


def test_gvs_parameter_gradient_passes_through_compiled_update():
    robot, _ = build_matched_gvs_pcs()
    params = robot.params

    @eqx.filter_jit
    def mass_summary(density):
        current = params.replace(
            segments=tuple(
                segment.replace(link=segment.link.replace(density=(density)[i]))
                for i, segment in enumerate(params.segments)
            )
        )
        return jnp.sum(robot.with_params(current).mass_matrices)

    gradient = jax.grad(mass_summary)(params._pack().link.density)

    assert gradient.shape == params._pack().link.density.shape
    assert jnp.all(jnp.isfinite(gradient))
    assert jnp.any(gradient != 0.0)


def test_gvs_parameter_structure_changes_require_reconstruction():
    robot, _ = build_matched_gvs_pcs()
    wrong_shape = eqx.tree_at(
        lambda params: params.segments[0].link.length,
        robot.params,
        jnp.ones((2,), dtype=jnp.float64),
    )

    with pytest.raises(ValueError, match="shape|contain"):
        robot.with_params(wrong_shape)


def test_params_from_segments_stores_resolved_max_dof():
    segment = GVSSegment(
        link=LinkSpec.circular(
            young_modulus=1e6,
            shear_modulus=1e6 / 2.9,
            density=1000.0,
            material_damping_coefficient=0.0,
            length=0.2,
            radius=0.02,
            reference_strain=[0, 0, 0, 1, 0, 0],
        ),
        joint=JointSpec(type="fixed"),
        strain_parameterization=FixedBasisStrainParameterization(
            family="monomial",
            components=(
                "kappa_x",
                "kappa_y",
                "kappa_z",
                "sigma_x",
                "sigma_y",
                "sigma_z",
            ),
            order=0,
        ),
        num_gauss_points=5,
    )

    params, structure = GVS.params_from_segments(
        [segment], gravity=jnp.array([0.0, 0.0, -9.81])
    )

    assert structure.max_dof == params._pack().joint.stiffness.shape[1] == 6

    invalid = params.replace(
        segments=(
            params.segments[0].replace(
                joint=params.segments[0].joint.replace(
                    stiffness=jnp.zeros((7, 7)),
                    damping=jnp.zeros((7, 7)),
                ),
            ),
        )
    )
    with pytest.raises(ValueError, match="joint"):
        GVS(invalid, structure)


def test_params_from_segments_uses_spatial_environment_defaults():
    segment = GVSSegment(
        link=LinkSpec.circular(
            young_modulus=1e6,
            shear_modulus=1e6 / 2.9,
            density=1000.0,
            material_damping_coefficient=0.0,
            length=0.2,
            radius=0.02,
            reference_strain=[0, 0, 0, 1, 0, 0],
        ),
        joint=JointSpec(type="fixed"),
        strain_parameterization=FixedBasisStrainParameterization(
            family="monomial",
            components=(
                "kappa_x",
                "kappa_y",
                "kappa_z",
                "sigma_x",
                "sigma_y",
                "sigma_z",
            ),
            order=0,
        ),
        num_gauss_points=5,
    )

    params, structure = GVS.params_from_segments([segment])
    robot = GVS(params=params, structure=structure)

    assert_allclose(
        robot.fixed_base_pose,
        jnp.array([0.0, -jnp.sqrt(0.5), 0.0, jnp.sqrt(0.5), 0.0, 0.0, 0.0]),
    )
    assert_allclose(params.gravity, jnp.array([0.0, 0.0, -9.81]))


def build_varied_basis_gvs(num_segments: int = 3) -> GVS:
    """
    Initialize a GVS robot with a configurable number of segments, mixing joint families and
    non-constant strain bases across the structure.
    """
    if num_segments < 1:
        raise ValueError("num_segments must be at least 1")

    pattern_count = 3
    axes_cycle = ("x", "y", "z")
    planes_cycle = ("xy", "yz", "xz")

    def _circular_link(idx: int) -> LinkSpec:
        repeat = idx // pattern_count
        scale = 1.0 + 0.04 * repeat
        r_i = 0.015 + 0.0008 * repeat
        r_f = r_i + 0.003 + 0.0004 * repeat
        return LinkSpec.circular(
            young_modulus=1.2e6,
            shear_modulus=1.2e6 / (2 * 1.45),
            density=950.0,
            material_damping_coefficient=5.0,
            length=float(0.25 * scale),
            radius=LinearProfile(float(r_i), float(r_f)),
            reference_strain=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        )

    def _rectangular_link(idx: int) -> LinkSpec:
        repeat = idx // pattern_count
        scale = 1.0 + 0.03 * repeat
        h_i = 0.03 + 0.001 * repeat
        h_f = max(0.022, h_i * 0.9)
        w_i = 0.02 + 0.0008 * repeat
        w_f = max(0.016, w_i * 0.88)
        return LinkSpec.rectangular(
            young_modulus=9.5e5,
            shear_modulus=9.5e5 / (2 * 1.38),
            density=1025.0,
            material_damping_coefficient=4.0,
            length=float(0.18 * scale),
            height=LinearProfile(float(h_i), float(h_f)),
            width=LinearProfile(float(w_i), float(w_f)),
            reference_strain=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        )

    def _elliptical_link(idx: int) -> LinkSpec:
        repeat = idx // pattern_count
        scale = 1.0 + 0.025 * repeat
        a_i = max(0.016, 0.02 - 0.0006 * repeat)
        a_f = max(0.014, a_i * 0.92)
        b_i = 0.015 + 0.0007 * repeat
        b_f = b_i * 1.05
        xi_sigma = max(0.7, 0.9 - 0.05 * repeat)
        return LinkSpec.elliptical(
            young_modulus=8.0e5,
            shear_modulus=8.0e5 / (2 * 1.4),
            density=980.0,
            material_damping_coefficient=3.5,
            length=float(0.22 * scale),
            semi_major=LinearProfile(float(a_i), float(a_f)),
            semi_minor=LinearProfile(float(b_i), float(b_f)),
            reference_strain=[0.2 + 0.02 * repeat, 0.0, 0.0, xi_sigma, 0.0, 0.0],
        )

    def _revolute_joint(idx: int) -> JointSpec:
        axis = axes_cycle[idx % len(axes_cycle)]
        return JointSpec(type="revolute", axis=axis)

    def _planar_joint(idx: int) -> JointSpec:
        repeat = idx // pattern_count
        plane = planes_cycle[(idx + repeat) % len(planes_cycle)]
        return JointSpec(type="planar", plane=plane)

    def _helical_joint(idx: int) -> JointSpec:
        repeat = idx // pattern_count
        axis = axes_cycle[(idx + 1) % len(axes_cycle)]
        pitch = 0.02 + 0.003 * repeat
        return JointSpec(type="helical", axis=axis, pitch=float(pitch))

    def _monomial_basis(idx: int) -> FixedBasisStrainParameterization:
        repeat = idx // pattern_count
        extra = repeat % 2
        return FixedBasisStrainParameterization(
            family="monomial",
            components=("kappa_x", "kappa_y", "sigma_x"),
            order=(
                2 + extra,
                1 + (idx % 2),
                2 + ((idx + repeat) % 2),
            ),
        )

    def _legendre_basis(idx: int) -> FixedBasisStrainParameterization:
        repeat = idx // pattern_count
        return FixedBasisStrainParameterization(
            family="legendre",
            components=("kappa_y", "kappa_z", "sigma_y"),
            order=(
                2 + (repeat % 2),
                1 + ((idx + 1) % 2),
                1 + (repeat % 3),
            ),
        )

    def _fourier_basis(idx: int) -> FixedBasisStrainParameterization:
        repeat = idx // pattern_count
        return FixedBasisStrainParameterization(
            family="fourier",
            components=("kappa_x", "kappa_z", "sigma_x", "sigma_z"),
            order=(
                1 + (idx % 2),
                2 + (repeat % 2),
                1 + ((idx + repeat) % 2),
                1 + ((repeat + 1) % 2),
            ),
        )

    def _monomial_gauss(idx: int) -> int:
        repeat = idx // pattern_count
        return 6 + (repeat % 2)

    def _legendre_gauss(idx: int) -> int:
        repeat = idx // pattern_count
        return 7 + (repeat % 2)

    def _fourier_gauss(idx: int) -> int:
        repeat = idx // pattern_count
        return 6 + ((repeat + 1) % 2)

    pattern_builders = (
        {
            "link": _circular_link,
            "joint": _revolute_joint,
            "basis": _monomial_basis,
            "n_gauss": _monomial_gauss,
        },
        {
            "link": _rectangular_link,
            "joint": _planar_joint,
            "basis": _legendre_basis,
            "n_gauss": _legendre_gauss,
        },
        {
            "link": _elliptical_link,
            "joint": _helical_joint,
            "basis": _fourier_basis,
            "n_gauss": _fourier_gauss,
        },
    )

    segments: list[GVSSegment] = []

    for idx in range(num_segments):
        pattern = pattern_builders[idx % pattern_count]
        segments.append(
            GVSSegment(
                link=pattern["link"](idx),
                joint=pattern["joint"](idx),
                strain_parameterization=pattern["basis"](idx),
                num_gauss_points=int(pattern["n_gauss"](idx)),
            )
        )

    return GVS.from_segments(segments, gravity=jnp.array([0.0, 0.0, -9.81]))


def build_constant_strain_gvs(
    num_segments: int = 1,
    selector_per_segment: tuple[bool, ...] | None = None,
    max_dof: int | None = None,
    segment_length: float = 0.2,
    scale_rotational_basis_by_length: bool = False,
) -> GVS:
    if selector_per_segment is None:
        selector_per_segment = (True, True, True, True, True, True)

    segments = [
        GVSSegment(
            link=LinkSpec.circular(
                young_modulus=1e6,
                shear_modulus=1e6 / 3.0,
                density=1000.0,
                material_damping_coefficient=0.0,
                length=segment_length,
                radius=0.02,
                reference_strain=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            ),
            joint=JointSpec(type="fixed"),
            strain_parameterization=FixedBasisStrainParameterization(
                family="monomial",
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
                        [int(active) for active in selector_per_segment],
                        strict=True,
                    )
                    if active
                ),
                order=tuple(
                    value
                    for value, active in zip(
                        [0, 0, 0, 0, 0, 0],
                        [int(active) for active in selector_per_segment],
                        strict=True,
                    )
                    if active
                ),
            ),
            num_gauss_points=5,
        )
        for _ in range(num_segments)
    ]

    params, structure = gvs_params_from_segments(
        segments,
        gravity=jnp.array([0.0, 0.0, -9.81]),
        max_dof=max_dof,
        scale_rotational_basis_by_length=scale_rotational_basis_by_length,
    )
    return GVS(params=params, structure=structure, base_pose=spatial_base_pose())


def test_gvs_dynamics_prefix_bucket_count_is_configurable() -> None:
    default = build_constant_strain_gvs(num_segments=3)
    one_bucket = GVS(
        params=default.params,
        structure=default.structure,
        num_dynamics_prefix_buckets=1,
        base_pose=default.fixed_base_pose,
    )
    many_buckets = GVS(
        params=default.params,
        structure=default.structure,
        num_dynamics_prefix_buckets=16,
        base_pose=default.fixed_base_pose,
    )
    q = jnp.linspace(-0.02, 0.02, default.num_internal_dofs)
    qd = jnp.linspace(0.03, -0.03, default.num_internal_dofs)

    assert default.num_dynamics_prefix_buckets == 4
    assert one_bucket.num_dynamics_prefix_buckets == 1
    assert many_buckets.num_dynamics_prefix_buckets == 16
    expected = default.dynamics_terms(q, qd)
    for actual in (
        one_bucket.dynamics_terms(q, qd),
        many_buckets.dynamics_terms(q, qd),
    ):
        for actual_term, expected_term in zip(actual, expected, strict=True):
            assert_allclose(actual_term, expected_term, rtol=RTOL, atol=ATOL)

    tangent = (0.1 * jnp.ones_like(q), -0.2 * jnp.ones_like(qd))

    def dynamics_jvp(robot: GVS):
        return jvp(
            lambda state: robot.dynamics_terms(*state),
            ((q, qd),),
            (tangent,),
        )

    expected_primal, expected_tangent = dynamics_jvp(default)
    for robot in (one_bucket, many_buckets):
        actual_primal, actual_tangent = dynamics_jvp(robot)
        for actual_tree, expected_tree in (
            (actual_primal, expected_primal),
            (actual_tangent, expected_tangent),
        ):
            for actual_term, expected_term in zip(
                actual_tree, expected_tree, strict=True
            ):
                assert_allclose(actual_term, expected_term, rtol=RTOL, atol=ATOL)


def test_gvs_backend_params_default_and_override() -> None:
    """Expose the selected cooperative Warp block size on each GVS model."""

    default = build_constant_strain_gvs(num_segments=2)
    configured = GVS(
        params=default.params,
        structure=default.structure,
        backend_params=GVSBackendParams(warp_block_dim=192),
        base_pose=default.fixed_base_pose,
    )

    assert default.backend_params.warp_block_dim == 64
    assert configured.backend_params.warp_block_dim == 192


@pytest.mark.parametrize(
    ("value", "error"),
    [(0, ValueError), (-1, ValueError), (True, TypeError), (2.0, TypeError)],
)
def test_gvs_dynamics_prefix_bucket_count_validation(value, error) -> None:
    default = build_constant_strain_gvs()
    with pytest.raises(error, match="num_dynamics_prefix_buckets"):
        GVS(
            params=default.params,
            structure=default.structure,
            num_dynamics_prefix_buckets=value,
        )


def _basis_test_segment(
    basis: FixedBasisStrainParameterization, joint: JointSpec
) -> GVSSegment:
    """Create a small segment for checking construction against analytic data.

    Args:
        basis: Link strain-basis specification.
        joint: Proximal joint specification.

    Returns:
        A circular segment with five interior quadrature points.
    """
    return GVSSegment(
        link=LinkSpec.circular(
            reference_strain=[0, 0, 0, 1, 0, 0],
            length=0.12,
            radius=0.01,
            density=1000.0,
            young_modulus=2e5,
            shear_modulus=8e4,
            material_damping_coefficient=0.1,
        ),
        joint=joint,
        strain_parameterization=basis,
        num_gauss_points=5,
    )


def _analytic_strain_basis_values(family: str, points: onp.ndarray) -> onp.ndarray:
    """Evaluate the first three scalar functions of a supported strain basis.

    Args:
        family: One of the six supported GVS strain-basis names.
        points: Normalized material coordinates of shape ``(point_count,)``.

    Returns:
        Independent NumPy reference values of shape ``(point_count, 3)``.
    """
    x = points
    z = 2 * x - 1
    if family == "monomial":
        return onp.stack([onp.ones_like(x), x, x * x], axis=-1)
    if family == "legendre":
        return onp.stack([onp.ones_like(x), z, (3 * z * z - 1) / 2], axis=-1)
    if family == "chebyshev":
        return onp.stack([onp.ones_like(x), z, 2 * z * z - 1], axis=-1)
    if family == "fourier":
        return onp.stack(
            [onp.ones_like(x), onp.cos(2 * onp.pi * x), onp.sin(2 * onp.pi * x)],
            axis=-1,
        )
    distance = x[:, None] - onp.array([0.0, 0.5, 1.0])
    if family == "gaussian":
        return onp.exp(-((4 * onp.sqrt(onp.log(2)) * distance) ** 2))
    return 1 / onp.sqrt(1 + (4 * onp.sqrt(3) * distance) ** 2)


def test_runtime_assembly_preserves_default_precision_with_float32_params():
    """Keep runtime precision when stacking segments with lower-precision inputs.

    Returns:
        None. Assertions check padded arrays for fixed and revolute segments.
    """
    basis = FixedBasisStrainParameterization(
        family="legendre", components=("kappa_y",), order=2
    )
    segments = [
        _basis_test_segment(basis, JointSpec.fixed()),
        _basis_test_segment(basis, JointSpec.revolute(axis="z")),
    ]
    params, structure = GVS.params_from_segments(segments, max_dof=5)
    params32 = jax.tree.map(
        lambda value: (
            value.astype(jnp.float32)
            if jnp.issubdtype(value.dtype, jnp.floating)
            else value
        ),
        params,
    )
    robot = GVS(params=params32, structure=structure)
    reference = GVS(params=params, structure=structure)
    for name in (
        "segment_lengths",
        "integration_points",
        "integration_weights",
        "mass_matrices",
        "B_joint",
        "B_Xs",
        "B_Z1",
        "B_Z2",
        "xi_ref_joint",
        "xi_ref_Xs",
        "radius_params",
    ):
        actual = getattr(robot, name)
        assert actual.dtype == jnp.float64
        assert_allclose(actual, getattr(reference, name), rtol=2e-6, atol=1e-8)
    assert_allclose(robot.dofs_per_segment, [[0, 3], [1, 3]])


@pytest.mark.parametrize(
    "family", ["monomial", "legendre", "chebyshev", "fourier", "gaussian", "imq"]
)
def test_constructed_bases_match_analytic_values_and_changed_points(family):
    """Check all basis families, Magnus samples, padding, and dynamic points.

    Args:
        family: Strain-basis family selected by pytest.

    Returns:
        None. Assertions compare construction and JVPs with NumPy references.
    """
    basis = FixedBasisStrainParameterization(
        family=family, components=("kappa_y",), order=1 if family == "fourier" else 2
    )
    robot = GVS.from_segments(
        [_basis_test_segment(basis, JointSpec.fixed())], max_dof=5
    )
    nodes = onp.asarray(robot.integration_points[0])
    for actual, points in [
        (robot.B_Xs[0], nodes),
        (robot.B_Z1[0], nodes[:-1] + robot.Z1 * onp.diff(nodes)),
        (robot.B_Z2[0], nodes[:-1] + robot.Z2 * onp.diff(nodes)),
    ]:
        expected = onp.zeros_like(actual)
        expected[:, 1, :3] = _analytic_strain_basis_values(family, points)
        assert_allclose(actual, expected, rtol=1e-12, atol=1e-13)
    for shift in (0.0, 0.03):
        points = jnp.asarray([0.13, 0.39, 0.77]) + shift
        values, derivatives = jax.jvp(
            lambda p: _strain_basis_at_points(robot.structure.segments[0].basis, p, 5),
            (points,),
            (jnp.ones_like(points),),
        )
        assert_allclose(
            values[:, 1, :3],
            _analytic_strain_basis_values(family, onp.asarray(points)),
            rtol=1e-12,
            atol=1e-13,
        )
        h = 1e-6
        expected = (
            _analytic_strain_basis_values(family, onp.asarray(points) + h)
            - _analytic_strain_basis_values(family, onp.asarray(points) - h)
        ) / (2 * h)
        assert_allclose(derivatives[:, 1, :3], expected, rtol=1e-7, atol=1e-8)


@pytest.mark.parametrize(
    "joint",
    [
        "fixed",
        "free",
        "spherical",
        "planar",
        "cylindrical",
        "helical",
        "prismatic",
        "revolute",
    ],
)
def test_constructed_joint_basis_matches_spatial_axes(joint):
    """Check static joint dispatch against analytical spatial basis columns.

    Args:
        joint: Joint family selected by pytest; axis y and plane xz are used.

    Returns:
        None. Assertions check joint basis columns and zero padding.
    """
    basis = FixedBasisStrainParameterization(
        family="monomial", components=("kappa_y",), order=0
    )
    spec = JointSpec(type=joint, axis="y", plane="xz", pitch=0.03)
    robot = GVS.from_segments([_basis_test_segment(basis, spec)], max_dof=6)
    eye = onp.eye(6)
    references = {
        "fixed": eye[:, :0],
        "free": eye,
        "spherical": eye[:, :3],
        "planar": eye[:, [1, 3, 5]],
        "cylindrical": eye[:, [1, 4]],
        "helical": (eye[:, 1] + 0.03 * eye[:, 4])[:, None],
        "prismatic": eye[:, [4]],
        "revolute": eye[:, [1]],
    }
    expected = onp.zeros((6, 6))
    columns = references[joint]
    expected[:, : columns.shape[1]] = columns
    assert_allclose(robot.B_joint[0], expected, rtol=0, atol=0)


def test_gvs_segment_factories_match_explicit_constructor() -> None:
    segments = [
        GVSSegment(
            link=LinkSpec.circular(
                young_modulus=1.0e6,
                shear_modulus=1.0e6 / 2.9,
                density=1000.0,
                material_damping_coefficient=1.0,
                length=0.2,
                radius=0.02,
                reference_strain=[0, 0, 0, 1, 0, 0],
            ),
            joint=JointSpec(type="fixed"),
            strain_parameterization=FixedBasisStrainParameterization(
                family="monomial",
                components=("kappa_x", "kappa_y", "kappa_z", "sigma_x"),
                order=0,
            ),
            num_gauss_points=5,
        ),
        GVSSegment(
            link=LinkSpec.rectangular(
                young_modulus=9.0e5,
                shear_modulus=9.0e5 / 2.8,
                density=950.0,
                material_damping_coefficient=2.0,
                length=0.15,
                height=0.03,
                width=0.02,
                reference_strain=[0, 0, 0, 1, 0, 0],
            ),
            joint=JointSpec(type="revolute", axis="z", stiffness=jnp.array([[0.3]])),
            strain_parameterization=FixedBasisStrainParameterization(
                family="legendre",
                components=("kappa_y", "kappa_z"),
                order=1,
            ),
            num_gauss_points=6,
        ),
    ]
    gravity = jnp.array([0.0, 0.0, -9.81])

    params, structure = GVS.params_from_segments(
        segments,
        gravity=gravity,
        max_dof=6,
    )
    explicit = GVS(params=params, structure=structure, base_pose=spatial_base_pose())
    factory = GVS.from_segments(
        segments,
        gravity=gravity,
        base_pose=spatial_base_pose(),
        max_dof=6,
    )

    assert_allclose(
        factory.params._pack(factory.structure).link.length, params._pack().link.length
    )
    assert_allclose(
        factory.params._pack(factory.structure).joint.stiffness,
        explicit.params._pack(explicit.structure).joint.stiffness,
    )
    assert_allclose(
        factory.cross_section_geometry_index, explicit.cross_section_geometry_index
    )
    assert int(factory.cross_section_geometry_index[0]) == CrossSectionGeometry.CIRCULAR
    assert (
        int(factory.cross_section_geometry_index[1]) == CrossSectionGeometry.RECTANGULAR
    )


def test_gvs_structure_contains_only_static_segment_choices() -> None:
    segment = GVSSegment(
        link=LinkSpec.circular(
            young_modulus=1.0e6,
            shear_modulus=1.0e6 / 2.9,
            density=1000.0,
            material_damping_coefficient=1.0,
            length=0.2,
            radius=0.02,
            reference_strain=[0, 0, 0, 1, 0, 0],
        ),
        joint=JointSpec(type="revolute", axis="z", stiffness=jnp.array([[0.3]])),
        strain_parameterization=FixedBasisStrainParameterization(
            family="monomial",
            components=("kappa_x", "kappa_y"),
            order=(
                0,
                1,
            ),
        ),
        num_gauss_points=5,
    )
    params, structure = GVS.params_from_segments(
        [segment],
        gravity=jnp.array([0.0, 0.0, -9.81]),
        max_dof=6,
    )
    stored_segment = structure.segments[0]

    assert stored_segment.link.cross_section_geometry == CrossSectionGeometry.CIRCULAR
    for dynamic_name in ("E", "L", "rho", "r_i"):
        assert not hasattr(stored_segment.link, dynamic_name)
    assert stored_segment.joint.type == "revolute"
    assert stored_segment.joint.axis == "z"
    assert not hasattr(stored_segment.joint, "stiffness")
    assert stored_segment.basis.strain_selector == (1, 1, 0, 0, 0, 0)
    assert stored_segment.basis.basis_order == (0, 1, 0, 0, 0, 0)
    assert not hasattr(stored_segment.basis, "xi_ref")
    assert_allclose(params._pack().joint.stiffness[0, 0, 0], 0.3)


def sample_arc_lengths(robot: GVS) -> jnp.ndarray:
    lengths = jnp.asarray(robot.segment_length)
    cumulative = jnp.cumsum(lengths)
    total = float(cumulative[-1])

    near_zero = max(total * 1e-3, 1e-9)
    mids = (cumulative - lengths / 2.0).tolist()
    boundaries = cumulative.tolist()

    values = [near_zero] + mids + boundaries
    unique_sorted = sorted({float(v) for v in values if 0.0 < float(v) <= total})
    return jnp.asarray(unique_sorted, dtype=jnp.float64)


def strict_interior_arc_lengths(robot: GVS) -> jnp.ndarray:
    fractions = jnp.asarray([0.37], dtype=jnp.float64)
    starts = robot.segment_end_positions[:-1, None]
    lengths = robot.segment_length[:, None]
    return (starts + lengths * fractions).reshape(-1)


def tip_arc_lengths(robot: GVS) -> jnp.ndarray:
    return jnp.asarray(robot.segment_end_positions[1:], dtype=jnp.float64)


def random_q(robot: GVS, key, scale: float = 0.05) -> jnp.ndarray:
    dof = int(robot.num_internal_dofs)
    return scale * jax.random.normal(key, (dof,), dtype=jnp.float64)


def expected_selection_basis(num_rows: int, active_indices: tuple[int, ...]) -> Array:
    basis = jnp.zeros((num_rows, len(active_indices)), dtype=jnp.float64)
    for col, row in enumerate(active_indices):
        basis = basis.at[row, col].set(1.0)
    return basis


def se3_inverse(g: jnp.ndarray) -> jnp.ndarray:
    R = g[:3, :3]
    p = g[:3, 3]
    R_T = R.T
    g_inv = jnp.eye(4, dtype=jnp.float64)
    g_inv = g_inv.at[:3, :3].set(R_T)
    g_inv = g_inv.at[:3, 3].set(-R_T @ p)
    return g_inv


def se3_tangent_to_body_twist(
    g_inv: jnp.ndarray, g_tangent: jnp.ndarray
) -> jnp.ndarray:
    xi_hat_body = g_inv @ g_tangent
    skew_body = 0.5 * (xi_hat_body[:3, :3] - xi_hat_body[:3, :3].T)
    omega = jnp.array(
        [
            skew_body[2, 1],
            skew_body[0, 2],
            skew_body[1, 0],
        ],
        dtype=jnp.float64,
    )
    v_body = xi_hat_body[:3, 3]
    return jnp.concatenate((omega, v_body))


def body_twist_between(g_base: jnp.ndarray, g_target: jnp.ndarray) -> jnp.ndarray:
    g_rel = se3_inverse(g_base) @ g_target
    xi = se3.log(g_rel, eps=1e-12)
    R = g_rel[:3, :3]
    omega = xi[:3]
    alt_omega = 0.5 * jnp.array(
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]],
        dtype=jnp.float64,
    )
    omega = jnp.where(jnp.linalg.norm(omega) < 1e-10, alt_omega, omega)
    return xi.at[:3].set(omega)


def spatial_from_body(g: jnp.ndarray, xi_body: jnp.ndarray) -> jnp.ndarray:
    g_rot = jnp.block(
        [[g[:3, :3], jnp.zeros((3, 1))], [jnp.zeros((1, 3)), jnp.ones((1, 1))]]
    )
    return se3.adjoint(g_rot) @ xi_body


def segment_tip_transforms(robot: GVS, q: jnp.ndarray) -> jnp.ndarray:
    s_tips = tip_arc_lengths(robot)
    return stack_forward_kinematics(robot, q, s_tips)


def build_full_and_reduced_constant_strain_gvs(
    num_segments: int, selector_per_segment: tuple[bool, ...]
) -> tuple[GVS, GVS, jnp.ndarray]:
    full = build_constant_strain_gvs(num_segments=num_segments, max_dof=6)
    reduced = build_constant_strain_gvs(
        num_segments=num_segments,
        selector_per_segment=selector_per_segment,
        max_dof=6,
    )
    B = jnp.zeros((int(full.num_internal_dofs), int(reduced.num_internal_dofs)))
    col = 0
    for segment_idx in range(num_segments):
        for component_idx, active in enumerate(selector_per_segment):
            if active:
                B = B.at[6 * segment_idx + component_idx, col].set(1.0)
                col += 1
    return full, reduced, B


def stack_forward_kinematics(
    robot: GVS, q: jnp.ndarray, s_points: jnp.ndarray
) -> jnp.ndarray:
    s_array = onp.asarray(s_points, dtype=float)
    return jnp.stack(
        [robot.forward_kinematics(q, float(s)) for s in s_array],
        axis=0,
    )


def stack_jacobians(robot: GVS, q: jnp.ndarray, s_points: jnp.ndarray) -> jnp.ndarray:
    s_array = onp.asarray(s_points, dtype=float)
    return jnp.stack(
        [robot.jacobian_bodyframe(q, float(s)) for s in s_array],
        axis=0,
    )


def stack_jacobian_time_derivatives(
    robot: GVS, q: jnp.ndarray, qd: jnp.ndarray, s_points: jnp.ndarray
) -> jnp.ndarray:
    s_array = onp.asarray(s_points, dtype=float)
    return jnp.stack(
        [
            robot.jacobian_and_time_derivative_bodyframe(q, qd, float(s))[1]
            for s in s_array
        ],
        axis=0,
    )


def gvs_jacobian_inertialframe_from_body(
    robot_gvs: GVS, q: jnp.ndarray, s: jnp.ndarray
) -> jnp.ndarray:
    """Compute inertial-frame Jacobian for GVS from its body-frame Jacobian.

    This mirrors PCS.jacobian_inertialframe: J_global = Ad_{[R,0;0,1]} @ J_body.
    """
    J_local = robot_gvs.jacobian_bodyframe(q, s)
    g_s = robot_gvs.forward_kinematics(q, s)
    g_s_wo_rot = jnp.block(
        [[g_s[:3, :3], jnp.zeros((3, 1))], [jnp.zeros((1, 3)), jnp.ones((1, 1))]]
    )
    Adj_g = se3.adjoint(g_s_wo_rot)
    return Adj_g @ J_local


def _assert_gvs_pcs_coherence(num_segments: int) -> None:
    print("\nTesting GVS-PCS coherence for", num_segments, "segments")
    robot_gvs, robot_pcs = build_matched_gvs_pcs(num_segments)
    n = int(robot_gvs.num_internal_dofs)

    zero_cfg = jnp.zeros((n,), dtype=jnp.float64)
    zero_vel = jnp.zeros((n,), dtype=jnp.float64)

    linear_cfg = jnp.linspace(0.01, 0.01 * n, n, dtype=jnp.float64)
    linear_vel = jnp.linspace(-0.02, -0.02 * n, n, dtype=jnp.float64)

    config_velocity_cases = (
        (zero_cfg, zero_vel),
        (linear_cfg, linear_vel),
    )

    for i in range(NUM_RANDOM_SAMPLES):
        key = jax.random.PRNGKey(100 + i)
        key_q, key_qd = jax.random.split(key)
        q_random = random_q(robot_gvs, key_q, scale=0.05)
        qd_random = random_q(robot_gvs, key_qd, scale=0.1)
        config_velocity_cases += ((q_random, qd_random),)

    L_total = float(jnp.sum(robot_gvs.length))
    s_candidates = jnp.concatenate(
        [
            jnp.asarray([0.0], dtype=jnp.float64),
            sample_arc_lengths(robot_gvs),
            tip_arc_lengths(robot_gvs),
            jnp.asarray([L_total], dtype=jnp.float64),
        ]
    )
    s_points = jnp.unique(s_candidates)
    s_loop = onp.asarray(s_points, dtype=float)

    for q, qd in config_velocity_cases:
        for s in s_loop:
            print("q =\n", q)
            print("qd =\n", qd)
            print("s =", s)

            # check the forward kinematics
            g_gvs = robot_gvs.forward_kinematics(q, s)
            g_pcs = robot_pcs.forward_kinematics(q, s)
            assert_allclose(
                g_gvs, g_pcs, rtol=RTOL, atol=ATOL, err_msg=f"FK mismatch at s={s}"
            )

            # check the Jacobians in body frames
            Jb_gvs = robot_gvs.jacobian_bodyframe(q, s)
            Jb_pcs = robot_pcs.jacobian_bodyframe(q, s)
            assert_allclose(
                Jb_gvs,
                Jb_pcs,
                rtol=RTOL,
                atol=ATOL,
                err_msg=f"Jacobian bodyframe mismatch at s={s}",
            )

            # check the Jacobians in inertial frames
            Ji_gvs = robot_gvs.jacobian_inertialframe(q, s)
            Ji_pcs = robot_pcs.jacobian_inertialframe(q, s)
            assert_allclose(
                Ji_gvs,
                Ji_pcs,
                rtol=RTOL,
                atol=ATOL,
                err_msg=f"Jacobian inertialframe mismatch at s={s}",
            )

            # check the Jacobian time derivatives in body frames
            Jb_gvs2, Jdb_gvs = robot_gvs.jacobian_and_time_derivative_bodyframe(
                q, qd, s
            )
            _, Jdb_pcs = robot_pcs.jacobian_and_time_derivative_bodyframe(q, qd, s)
            assert_allclose(
                Jb_gvs,
                Jb_gvs2,
                rtol=RTOL,
                atol=ATOL,
                err_msg=f"Jacobian bodyframe mismatch at s={s}",
            )
            assert_allclose(
                Jdb_gvs,
                Jdb_pcs,
                rtol=RTOL,
                atol=ATOL,
                err_msg=f"Jacobian time derivative bodyframe mismatch at s={s}",
            )

            # check the Jacobian time derivatives in inertial frames
            Ji_gvs2, Jdi_gvs = robot_gvs.jacobian_and_time_derivative_inertialframe(
                q, qd, s
            )
            _, Jdi_pcs = robot_pcs.jacobian_and_time_derivative_inertialframe(q, qd, s)
            assert_allclose(
                Ji_gvs,
                Ji_gvs2,
                rtol=RTOL,
                atol=ATOL,
                err_msg=f"Jacobian inertialframe mismatch at s={s}",
            )
            assert_allclose(
                Jdi_gvs,
                Jdi_pcs,
                rtol=RTOL,
                atol=ATOL,
                err_msg=f"Jacobian time derivative inertialframe mismatch at s={s}",
            )

        B_gvs = robot_gvs.inertia_matrix(q)
        B_pcs = robot_pcs.inertia_matrix(q)
        assert_allclose(B_gvs, B_pcs, rtol=RTOL, atol=ATOL)

        C_gvs = robot_gvs.coriolis_matrix(q, qd)
        C_pcs = robot_pcs.coriolis_matrix(q, qd)
        assert_allclose(C_gvs, C_pcs, rtol=RTOL, atol=ATOL)
        # coriolis forces
        tau_cor_gvs = C_gvs @ qd
        tau_cor_pcs = C_pcs @ qd
        assert_allclose(tau_cor_gvs, tau_cor_pcs, rtol=RTOL, atol=ATOL)

        K_gvs = robot_gvs.stiffness_matrix()
        K_pcs = robot_pcs.stiffness_matrix()
        assert_allclose(K_gvs, K_pcs, rtol=RTOL, atol=ATOL)

        G_gvs = robot_gvs.gravitational_force(q).reshape(-1)
        G_pcs = robot_pcs.gravitational_force(q).reshape(-1)
        assert_allclose(G_gvs, G_pcs, rtol=RTOL, atol=ATOL)

        kinetic_gvs = robot_gvs.kinetic_energy(q, qd)
        kinetic_pcs = robot_pcs.kinetic_energy(q, qd)
        assert_allclose(kinetic_gvs, kinetic_pcs, rtol=RTOL, atol=ATOL)

        potential_gvs = robot_gvs.potential_energy(q)
        potential_pcs = robot_pcs.potential_energy(q)
        assert_allclose(potential_gvs, potential_pcs, rtol=RTOL, atol=ATOL)

        gravitational_gvs = robot_gvs.gravitational_energy(q)
        gravitational_pcs = robot_pcs.gravitational_energy(q)
        assert_allclose(gravitational_gvs, gravitational_pcs, rtol=RTOL, atol=ATOL)

        total_gvs = robot_gvs.total_energy(q, qd)
        total_pcs = robot_pcs.total_energy(q, qd)
        assert_allclose(total_gvs, total_pcs, rtol=RTOL, atol=ATOL)

        y = jnp.concatenate([q, qd])
        u = jnp.zeros(n, dtype=jnp.float64)
        yd_gvs = robot_gvs.forward_dynamics(t=jnp.zeros(()), y=y, actuation_args=(u,))
        yd_pcs = robot_pcs.forward_dynamics(t=jnp.zeros(()), y=y, actuation_args=(u,))
        assert_allclose(yd_gvs, yd_pcs, rtol=RTOL, atol=ATOL)


def test_public_gvs_accessors_geometry_and_actuation_matrix() -> None:
    robot = build_varied_basis_gvs(num_segments=3)
    q = jnp.zeros((int(robot.num_internal_dofs),), dtype=jnp.float64)

    assert robot.is_planar is False
    assert_allclose(robot.length, jnp.sum(robot.segment_length), rtol=RTOL, atol=ATOL)
    assert_allclose(
        robot.segment_length,
        robot.params._pack(robot.structure).link.length,
        rtol=RTOL,
        atol=ATOL,
    )

    s_second = robot.segment_length[0] + 0.25 * robot.segment_length[1]
    segment_idx, s_local = robot.classify_segment(s_second)
    assert int(segment_idx) == 1
    assert_allclose(s_local, 0.25 * robot.segment_length[1], rtol=RTOL, atol=ATOL)

    tag, geom, inner = robot.cross_section_geometry(q, 0.5 * robot.segment_length[0])
    assert inner is None
    expected_radius = robot.radius_params[0, 0] + 0.5 * (
        robot.radius_params[0, 1] - robot.radius_params[0, 0]
    )
    assert int(tag) == CrossSectionGeometry.CIRCULAR
    assert_allclose(
        geom, jnp.array([expected_radius, expected_radius]), rtol=RTOL, atol=ATOL
    )

    tag, geom, inner = robot.cross_section_geometry(q, s_second)
    assert inner is None
    expected_width = robot.width_params[1, 0] + 0.25 * (
        robot.width_params[1, 1] - robot.width_params[1, 0]
    )
    expected_height = robot.height_params[1, 0] + 0.25 * (
        robot.height_params[1, 1] - robot.height_params[1, 0]
    )
    assert int(tag) == CrossSectionGeometry.RECTANGULAR
    assert_allclose(
        geom, jnp.array([expected_height, expected_width]), rtol=RTOL, atol=ATOL
    )

    s_third = (
        robot.segment_length[0]
        + robot.segment_length[1]
        + 0.75 * robot.segment_length[2]
    )
    tag, geom, inner = robot.cross_section_geometry(q, s_third)
    assert inner is None
    expected_a = robot.semi_major_params[2, 0] + 0.75 * (
        robot.semi_major_params[2, 1] - robot.semi_major_params[2, 0]
    )
    expected_b = robot.semi_minor_params[2, 0] + 0.75 * (
        robot.semi_minor_params[2, 1] - robot.semi_minor_params[2, 0]
    )
    assert int(tag) == CrossSectionGeometry.ELLIPTICAL
    assert_allclose(geom, jnp.array([expected_a, expected_b]), rtol=RTOL, atol=ATOL)

    robot.precompute()
    assert_allclose(robot.K_full, robot._stiffness_full_matrix(), rtol=RTOL, atol=ATOL)
    assert_allclose(robot.D_full, robot._damping_full_matrix(), rtol=RTOL, atol=ATOL)

    A = robot.actuation_matrix(q)
    assert A.shape == (robot.num_internal_dofs, robot.num_actuators)
    assert_allclose(A, jnp.eye(robot.num_actuators), rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("num_segments", [1, 2, 3])
def test_forward_kinematics_abscissa_batched_matches_pointwise_evaluation(
    num_segments: int,
) -> None:
    robot = build_varied_basis_gvs(num_segments=num_segments)
    total_length = float(robot.segment_end_positions[-1])

    q_keys = jax.random.split(jax.random.PRNGKey(888), NUM_RANDOM_SAMPLES)
    s_keys = jax.random.split(jax.random.PRNGKey(777), NUM_RANDOM_SAMPLES)

    num_points = max(3 * robot.num_segments, 3)

    for q_key, s_key in zip(q_keys, s_keys):
        q = random_q(robot, q_key, scale=0.05)
        random_points = jax.random.uniform(
            s_key,
            shape=(num_points,),
            minval=0.0,
            maxval=total_length,
            dtype=jnp.float64,
        )
        s_points = jnp.sort(
            jnp.concatenate(
                (
                    jnp.array([0.0, total_length], dtype=jnp.float64),
                    random_points,
                )
            )
        )

        g_batched = robot.forward_kinematics_abscissa_batched(q, s_points)
        g_expected = stack_forward_kinematics(robot, q, s_points)

        assert_allclose(g_batched, g_expected, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("num_segments", [1, 2, 3])
def test_forward_kinematics_tips_matches_pointwise_and_gauss(num_segments: int):
    robot = build_varied_basis_gvs(num_segments=num_segments)
    q = random_q(robot, jax.random.PRNGKey(1), scale=0.02)

    g_tips = robot.forward_kinematics_tips(q)
    s_tips = tip_arc_lengths(robot)
    g_expected = stack_forward_kinematics(robot, q, s_tips)

    q_gathered = robot._min_size_gathered(q)
    g_gauss_tips = robot._forward_kinematics_gauss(q_gathered)[:, -1]

    assert g_tips.shape == (num_segments, 4, 4)
    assert_allclose(g_tips, g_expected, rtol=TIP_RTOL, atol=TIP_ATOL)
    assert_allclose(g_tips, g_gauss_tips, rtol=TIP_RTOL, atol=TIP_ATOL)


@pytest.mark.parametrize("num_segments", [1, 2])
def test_jacobian_bodyframe_inertialframe_coherence(num_segments: int) -> None:
    robot = build_varied_basis_gvs(num_segments=num_segments)
    q = random_q(robot, jax.random.PRNGKey(1), scale=0.05)

    for s in sample_arc_lengths(robot):
        J_impl = robot.jacobian_inertialframe(q, float(s))
        J_body = robot.jacobian_bodyframe(q, float(s))
        J_expected = spatial_from_body(robot.forward_kinematics(q, float(s)), J_body)

        assert_allclose(J_impl, J_expected, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("num_segments", [1, 2])
def test_jacobian_bodyframe_matches_autodiff(num_segments: int) -> None:
    robot = build_varied_basis_gvs(num_segments=num_segments)
    key = jax.random.PRNGKey(6)
    q_keys = jax.random.split(key, NUM_RANDOM_SAMPLES)

    for q_key in q_keys:
        q = random_q(robot, q_key, scale=0.03)

        for s in sample_arc_lengths(robot):
            if s < 1e-3:
                continue

            s_val = float(s)
            J_body = robot.jacobian_bodyframe(q, s_val)
            g = robot.forward_kinematics(q, s_val)
            g_inv = se3_inverse(g)

            def fk(qq: jnp.ndarray, s_current: float = s_val) -> jnp.ndarray:
                return robot.forward_kinematics(qq, s_current)

            cols = []
            eye = jnp.eye(q.shape[0], dtype=jnp.float64)
            for j in range(q.shape[0]):
                _, g_tangent = jvp(fk, (q,), (eye[j],))
                cols.append(se3_tangent_to_body_twist(g_inv, g_tangent))

            J_ad = jnp.stack(cols, axis=1)
            assert_allclose(J_body, J_ad, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("num_segments", [1, 2, 3])
def test_jacobian_bodyframe_abscissa_batched_matches_pointwise_evaluation(
    num_segments: int,
) -> None:
    robot = build_varied_basis_gvs(num_segments=num_segments)
    total_length = float(robot.segment_end_positions[-1])

    q_keys = jax.random.split(jax.random.PRNGKey(4242), NUM_RANDOM_SAMPLES)
    s_keys = jax.random.split(jax.random.PRNGKey(1313), NUM_RANDOM_SAMPLES)

    num_points = max(3 * robot.num_segments, 3)

    for q_key, s_key in zip(q_keys, s_keys):
        q = random_q(robot, q_key, scale=0.05)
        random_points = jax.random.uniform(
            s_key,
            shape=(num_points,),
            minval=0.0,
            maxval=total_length,
            dtype=jnp.float64,
        )
        s_points = jnp.sort(
            jnp.concatenate(
                (
                    jnp.array([0.0, total_length], dtype=jnp.float64),
                    random_points,
                )
            )
        )

        J_batch = robot.jacobian_bodyframe_abscissa_batched(q, s_points)
        J_expected = stack_jacobians(robot, q, s_points)

        assert_allclose(J_batch, J_expected, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("num_segments", [1, 2])
def test_jacobian_inertialframe_matches_autodiff(num_segments: int):
    model = build_varied_basis_gvs(num_segments=num_segments)
    key = jax.random.PRNGKey(7)

    for q_key in jax.random.split(key, NUM_RANDOM_SAMPLES):
        q = random_q(model, q_key, scale=0.03)

        for s in sample_arc_lengths(model):
            if s < 1e-3:
                continue

            s_val = float(s)
            J_impl = model.jacobian_inertialframe(q, s_val)
            g = model.forward_kinematics(q, s_val)
            R = g[:3, :3]
            g_inv = se3_inverse(g)

            def fk(qq: Array, s_current: float = s_val) -> Array:
                return model.forward_kinematics(qq, s_current)

            n = q.shape[0]
            eye = jnp.eye(n)
            cols = []
            for j in range(n):
                _, g_tangent = jax.jvp(fk, (q,), (eye[j],))
                Xi_hat_body = g_inv @ g_tangent
                skew_body = 0.5 * (Xi_hat_body[:3, :3] - Xi_hat_body[:3, :3].T)
                omega = jnp.array(
                    [
                        skew_body[2, 1],
                        skew_body[0, 2],
                        skew_body[1, 0],
                    ]
                )
                v_body = Xi_hat_body[:3, 3]
                cols.append(jnp.concatenate((R @ omega, R @ v_body)))

            J_ad = jnp.stack(cols, axis=1)

            assert_allclose(
                J_impl,
                J_ad,
                rtol=1e-6,
                atol=1e-7,
                err_msg=(
                    f"num_segments={num_segments}, s={s}\n"
                    f"J_impl:\n{J_impl}\nJ_ad:\n{J_ad}"
                ),
            )


@pytest.mark.parametrize("num_segments", [1, 2])
def test_inertial_velocity_matches_central_differences(num_segments: int) -> None:
    robot = build_varied_basis_gvs(num_segments=num_segments)
    key_q, key_qd = jax.random.split(jax.random.PRNGKey(4))
    q_keys = jax.random.split(key_q, NUM_RANDOM_SAMPLES)
    qd_keys = jax.random.split(key_qd, NUM_RANDOM_SAMPLES)

    dt = 1e-6
    for q_key, qd_key in zip(q_keys, qd_keys):
        q = random_q(robot, q_key, scale=0.03)
        qd = random_q(robot, qd_key, scale=0.1)

        for s in sample_arc_lengths(robot):
            if s < 1e-3:
                continue

            J = robot.jacobian_inertialframe(q, float(s))
            xd_pred = J @ qd

            g0 = robot.forward_kinematics(q, float(s))
            g1 = robot.forward_kinematics(q + dt * qd, float(s))
            xi_body = body_twist_between(g0, g1) / dt
            xd_fd = spatial_from_body(g0, xi_body)

            assert_allclose(xd_pred, xd_fd, rtol=5e-5, atol=5e-7)


@pytest.mark.parametrize("num_segments", [1, 2])
def test_jacobian_inertialframe_matches_central_differences(num_segments: int) -> None:
    robot = build_varied_basis_gvs(num_segments=num_segments)
    key = jax.random.PRNGKey(5)

    delta = 1e-6
    for q_key in jax.random.split(key, NUM_RANDOM_SAMPLES):
        q = random_q(robot, q_key, scale=0.02)

        for s in sample_arc_lengths(robot):
            if s < 1e-3:
                continue

            J_impl = robot.jacobian_inertialframe(q, float(s))

            xi_cols = []
            eye = jnp.eye(q.shape[0], dtype=jnp.float64)
            for j in range(q.shape[0]):
                qp = q + delta * eye[j]
                qm = q - delta * eye[j]
                g_plus = robot.forward_kinematics(qp, float(s))
                g_minus = robot.forward_kinematics(qm, float(s))
                xi_body = body_twist_between(g_minus, g_plus) / (2 * delta)
                xi_cols.append(spatial_from_body(g_minus, xi_body))

            J_fd = jnp.stack(xi_cols, axis=1)
            J_body = robot.jacobian_bodyframe(q, float(s))
            J_rot_expected = spatial_from_body(
                robot.forward_kinematics(q, float(s)), J_body
            )

            assert_allclose(J_impl[:3], J_rot_expected[:3], rtol=1e-6, atol=1e-7)
            assert_allclose(J_impl[3:], J_fd[3:], rtol=1e-3, atol=5e-6)


@pytest.mark.parametrize("num_segments", [1, 2])
def test_jacobian_inertialframe_abscissa_batched_matches_pointwise_evaluation(
    num_segments: int,
) -> None:
    robot = build_varied_basis_gvs(num_segments=num_segments)
    total_length = float(robot.segment_end_positions[-1])

    q_keys = jax.random.split(jax.random.PRNGKey(4243), NUM_RANDOM_SAMPLES)
    s_keys = jax.random.split(jax.random.PRNGKey(1314), NUM_RANDOM_SAMPLES)

    num_points = max(3 * robot.num_segments, 3)

    for q_key, s_key in zip(q_keys, s_keys):
        q = random_q(robot, q_key, scale=0.05)
        random_points = jax.random.uniform(
            s_key,
            shape=(num_points,),
            minval=0.0,
            maxval=total_length,
            dtype=jnp.float64,
        )
        s_points = jnp.sort(
            jnp.concatenate(
                (
                    jnp.array([0.0, total_length], dtype=jnp.float64),
                    random_points,
                )
            )
        )

        J_batch = robot.jacobian_inertialframe_abscissa_batched(q, s_points)
        J_expected = jnp.stack(
            [robot.jacobian_inertialframe(q, float(s)) for s in s_points],
            axis=0,
        )

        assert_allclose(J_batch, J_expected, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("num_segments", [1, 2, 3])
def test_jacobian_tips_matches_pointwise_and_gauss(num_segments: int):
    robot = build_varied_basis_gvs(num_segments=num_segments)
    q = random_q(robot, jax.random.PRNGKey(2), scale=0.02)

    J_tips = robot.jacobian_tips(q)
    s_tips = tip_arc_lengths(robot)
    J_expected = jnp.stack(
        [robot.jacobian_inertialframe(q, float(s)) for s in s_tips],
        axis=0,
    )

    q_gathered = robot._min_size_gathered(q)
    J_local_gauss_tips = robot._jacobian_gauss(q_gathered)[:, -1] @ robot.active_dof_map
    g_tips = robot.forward_kinematics_tips(q)

    def rotate_pair(g_i: jax.Array, J_i: jax.Array) -> jax.Array:
        R = g_i[:3, :3]
        g_rot = jnp.block(
            [
                [R, jnp.zeros((3, 1), dtype=R.dtype)],
                [jnp.zeros((1, 3), dtype=R.dtype), jnp.ones((1, 1), dtype=R.dtype)],
            ]
        )
        return se3.adjoint(g_rot) @ J_i

    J_gauss_tips = jax.vmap(rotate_pair)(g_tips, J_local_gauss_tips)

    assert J_tips.shape == (num_segments, 6, robot.num_internal_dofs)
    assert_allclose(J_tips, J_expected, rtol=TIP_RTOL, atol=TIP_ATOL)
    assert_allclose(J_tips, J_gauss_tips, rtol=TIP_RTOL, atol=TIP_ATOL)


@pytest.mark.parametrize("num_segments", [1, 2])
def test_jacobian_and_time_derivative_bodyframe_matches_autograd_jvp(
    num_segments: int,
) -> None:
    robot = build_varied_basis_gvs(num_segments=num_segments)
    key = jax.random.PRNGKey(3)
    key_q, key_qd = jax.random.split(key)
    q_keys = jax.random.split(key_q, NUM_RANDOM_SAMPLES)
    qd_keys = jax.random.split(key_qd, NUM_RANDOM_SAMPLES)

    for q_key, qd_key in zip(q_keys, qd_keys):
        q = random_q(robot, q_key, scale=0.05)
        qd = random_q(robot, qd_key, scale=0.2)

        for s in sample_arc_lengths(robot):
            if s < 1e-3:
                continue

            s_val = float(s)

            def J_body(q_, s_current: float = s_val):
                return robot.jacobian_bodyframe(q_, s_current)

            _, Jd_jvp = jvp(J_body, (q,), (qd,))
            _, Jd_impl = robot.jacobian_and_time_derivative_bodyframe(q, qd, s_val)

            # product of Jd with qd
            Jd_jvp_product = Jd_jvp @ qd
            Jd_impl_product = Jd_impl @ qd

            # assert that the product of Jd with qd matches
            assert_allclose(Jd_impl_product, Jd_jvp_product, rtol=1e-6, atol=1e-7)
            # assert the full Jacobian time derivatives match
            assert_allclose(Jd_impl, Jd_jvp, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("num_segments", [1, 2])
def test_jacobian_time_derivative_bodyframe_matches_central_differences(
    num_segments: int,
) -> None:
    robot = build_varied_basis_gvs(num_segments=num_segments)
    key = jax.random.PRNGKey(4)
    key_q, key_qd = jax.random.split(key)
    q_keys = jax.random.split(key_q, NUM_RANDOM_SAMPLES)
    qd_keys = jax.random.split(key_qd, NUM_RANDOM_SAMPLES)

    delta = 1e-6
    for q_key, qd_key in zip(q_keys, qd_keys):
        q = random_q(robot, q_key, scale=0.05)
        qd = random_q(robot, qd_key, scale=0.2)

        for s in sample_arc_lengths(robot):
            if s < 1e-3:
                continue

            _, Jd_impl = robot.jacobian_and_time_derivative_bodyframe(q, qd, float(s))

            eye = jnp.eye(q.shape[0], dtype=jnp.float64)
            dJ_cols = []
            for j in range(q.shape[0]):
                qp = q + delta * eye[j]
                qm = q - delta * eye[j]
                Jp = robot.jacobian_bodyframe(qp, float(s))
                Jm = robot.jacobian_bodyframe(qm, float(s))
                dJ_cols.append((Jp - Jm) / (2 * delta))

            dJ_dq_fd = jnp.stack(dJ_cols, axis=-1)
            Jd_num = jnp.tensordot(dJ_dq_fd, qd, axes=([-1], [0]))

            assert_allclose(Jd_impl, Jd_num, rtol=1e-3, atol=5e-6)


@pytest.mark.parametrize("num_segments", [1, 2])
def test_jacobian_time_derivative_inertialframe_matches_autograd_jvp(
    num_segments: int,
) -> None:
    robot = build_varied_basis_gvs(num_segments=num_segments)
    key_q, key_qd = jax.random.split(jax.random.PRNGKey(3))
    q_keys = jax.random.split(key_q, NUM_RANDOM_SAMPLES)
    qd_keys = jax.random.split(key_qd, NUM_RANDOM_SAMPLES)

    for q_key, qd_key in zip(q_keys, qd_keys):
        q = random_q(robot, q_key, scale=0.05)
        qd = random_q(robot, qd_key, scale=0.2)

        for s in sample_arc_lengths(robot):
            if s < 1e-3:
                continue

            s_val = float(s)

            def J_global(q_, s_current: float = s_val):
                return robot.jacobian_inertialframe(q_, s_current)

            _, Jd_jvp = jvp(J_global, (q,), (qd,))
            _, Jd_impl = robot.jacobian_and_time_derivative_inertialframe(q, qd, s_val)

            assert_allclose(Jd_impl, Jd_jvp, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("num_segments", [1, 2, 3])
def test_jacobian_and_time_derivative_bodyframe_abscissa_batched_matches_pointwise_evaluation(
    num_segments: int,
) -> None:
    robot = build_varied_basis_gvs(num_segments=num_segments)
    dof = int(robot.num_internal_dofs)

    zero_cfg = jnp.zeros((dof,), dtype=jnp.float64)
    zero_vel = jnp.zeros((dof,), dtype=jnp.float64)

    q_random = random_q(robot, jax.random.PRNGKey(321), scale=0.05)
    qd_random = random_q(robot, jax.random.PRNGKey(4321), scale=0.1)

    s_points = sample_arc_lengths(robot)

    for q, qd in ((zero_cfg, zero_vel), (q_random, qd_random)):
        J_batch, Jd_batch = (
            robot.jacobian_and_time_derivative_bodyframe_abscissa_batched(
                q, qd, s_points
            )
        )

        for idx, s_val in enumerate(s_points):
            J_single, Jd_single = robot.jacobian_and_time_derivative_bodyframe(
                q, qd, float(s_val)
            )
            assert_allclose(J_batch[idx], J_single, rtol=RTOL, atol=ATOL)
            assert_allclose(Jd_batch[idx], Jd_single, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("num_segments", [1, 2])
def test_jacobian_and_time_derivative_inertialframe_abscissa_batched_matches_pointwise_evaluation(
    num_segments: int,
) -> None:
    robot = build_varied_basis_gvs(num_segments=num_segments)
    dof = int(robot.num_internal_dofs)

    zero_cfg = jnp.zeros((dof,), dtype=jnp.float64)
    zero_vel = jnp.zeros((dof,), dtype=jnp.float64)

    q_random = random_q(robot, jax.random.PRNGKey(7890), scale=0.05)
    qd_random = random_q(robot, jax.random.PRNGKey(9876), scale=0.1)

    s_points = sample_arc_lengths(robot)

    for q, qd in ((zero_cfg, zero_vel), (q_random, qd_random)):
        J_batch, Jd_batch = (
            robot.jacobian_and_time_derivative_inertialframe_abscissa_batched(
                q, qd, s_points
            )
        )

        for idx, s_val in enumerate(s_points):
            J_single, Jd_single = robot.jacobian_and_time_derivative_inertialframe(
                q, qd, float(s_val)
            )
            assert_allclose(J_batch[idx], J_single, rtol=RTOL, atol=ATOL)
            assert_allclose(Jd_batch[idx], Jd_single, rtol=RTOL, atol=ATOL)


def test_public_gvs_jacobian_adapters_match_inertialframe_methods() -> None:
    robot = build_varied_basis_gvs(num_segments=2)
    key_q, key_qd = jax.random.split(jax.random.PRNGKey(2026))
    q = random_q(robot, key_q, scale=0.03)
    qd = random_q(robot, key_qd, scale=0.04)
    s = 0.6 * robot.length
    s_ps = sample_arc_lengths(robot)

    assert_allclose(
        robot.forward_kinematics_abscissa_batched(q, s_ps),
        jax.vmap(robot.forward_kinematics, in_axes=(None, 0))(q, s_ps),
        rtol=RTOL,
        atol=ATOL,
    )
    assert_allclose(
        robot.jacobian_inertialframe_abscissa_batched(q, s_ps),
        jax.vmap(robot.jacobian_inertialframe, in_axes=(None, 0))(q, s_ps),
        rtol=RTOL,
        atol=ATOL,
    )
    poses, jacobians = (
        robot.forward_kinematics_and_jacobian_inertialframe_abscissa_batched(q, s_ps)
    )
    assert_allclose(
        poses,
        robot.forward_kinematics_abscissa_batched(q, s_ps),
        rtol=RTOL,
        atol=ATOL,
    )
    assert_allclose(
        jacobians,
        robot.jacobian_inertialframe_abscissa_batched(q, s_ps),
        rtol=RTOL,
        atol=ATOL,
    )

    assert_allclose(
        robot.jacobian(q, s),
        robot.jacobian_inertialframe(q, s),
        rtol=RTOL,
        atol=ATOL,
    )
    assert_allclose(
        robot.jacobian_abscissa_batched(q, s_ps),
        robot.jacobian_inertialframe_abscissa_batched(q, s_ps),
        rtol=RTOL,
        atol=ATOL,
    )

    J, Jd = robot.jacobian_and_time_derivative(q, qd, s)
    J_expected, Jd_expected = robot.jacobian_and_time_derivative_inertialframe(q, qd, s)
    assert_allclose(J, J_expected, rtol=RTOL, atol=ATOL)
    assert_allclose(Jd, Jd_expected, rtol=RTOL, atol=ATOL)

    J_batch, Jd_batch = robot.jacobian_and_time_derivative_abscissa_batched(q, qd, s_ps)
    J_batch_expected, Jd_batch_expected = (
        robot.jacobian_and_time_derivative_inertialframe_abscissa_batched(q, qd, s_ps)
    )
    assert_allclose(J_batch, J_batch_expected, rtol=RTOL, atol=ATOL)
    assert_allclose(Jd_batch, Jd_batch_expected, rtol=RTOL, atol=ATOL)


def test_gvs_arc_length_derivatives_match_autodiff() -> None:
    robot = build_varied_basis_gvs(num_segments=3)
    q = random_q(robot, jax.random.PRNGKey(2029), scale=0.03)

    for s in strict_interior_arc_lengths(robot):
        _, fk_s_autodiff = jvp(
            lambda s_: robot._forward_kinematics(q, s_),
            (s,),
            (jnp.ones_like(s),),
        )
        assert_allclose(
            robot.forward_kinematics_arc_length_derivative(q, s),
            fk_s_autodiff,
            rtol=1e-6,
            atol=1e-7,
        )

        _, Js_autodiff = jvp(
            lambda s_: robot._jacobian(q, s_),
            (s,),
            (jnp.ones_like(s),),
        )
        assert_allclose(
            robot.jacobian_arc_length_derivative(q, s),
            Js_autodiff,
            rtol=1e-5,
            atol=1e-6,
        )


@pytest.mark.usefixtures("analytical_derivatives")
def test_gvs_custom_jvps_include_arc_length_derivative() -> None:
    robot = build_varied_basis_gvs(num_segments=3)
    q = random_q(robot, jax.random.PRNGKey(2030), scale=0.03)
    qd = random_q(robot, jax.random.PRNGKey(2031), scale=0.02)
    s = strict_interior_arc_lengths(robot)[1]
    sd = jnp.array(0.37, dtype=jnp.float64)

    _, posed = jvp(
        lambda q_, s_: robot.forward_kinematics(q_, s_),
        (q, s),
        (qd, sd),
    )
    _, expected_posed = jvp(
        lambda q_, s_: robot._forward_kinematics(q_, s_),
        (q, s),
        (qd, sd),
    )
    assert_allclose(posed, expected_posed, rtol=1e-6, atol=1e-7)

    _, Jd = jvp(
        lambda q_, s_: robot.jacobian(q_, s_),
        (q, s),
        (qd, sd),
    )
    _, expected_Jd = jvp(
        lambda q_, s_: robot._jacobian(q_, s_),
        (q, s),
        (qd, sd),
    )
    assert_allclose(Jd, expected_Jd, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("num_segments", [1, 2, 3])
def test_inertia_matrix_matches_kinetic_energy_autodiff(num_segments: int):
    robot = build_varied_basis_gvs(num_segments=num_segments)
    key = jax.random.PRNGKey(2)
    q_keys = jax.random.split(key, NUM_RANDOM_SAMPLES)
    qd_keys = jax.random.split(key + 1, NUM_RANDOM_SAMPLES)

    for q_key, qd_key in zip(q_keys, qd_keys):
        q = random_q(robot, q_key, scale=0.05)
        qd = random_q(robot, qd_key, scale=0.2)

        B_impl = robot.inertia_matrix(q)

        def T_of_qd(qd_, q_current=q):
            return robot.kinetic_energy(q_current, qd_)

        dT_dqdsq = jacfwd(jax.grad(T_of_qd))(qd)
        B_expected = dT_dqdsq

        assert_allclose(B_impl, B_expected, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("num_segments", [1, 2, 3])
def test_coriolis_force_with_christoffel_symbols(num_segments: int):
    robot = build_varied_basis_gvs(num_segments=num_segments)
    key = jax.random.PRNGKey(9)
    key_q, key_qd = jax.random.split(key)
    q_keys = jax.random.split(key_q, NUM_RANDOM_SAMPLES)
    qd_keys = jax.random.split(key_qd, NUM_RANDOM_SAMPLES)

    for q_key, qd_key in zip(q_keys, qd_keys):
        q = random_q(robot, q_key, scale=0.05)
        qd = random_q(robot, qd_key, scale=0.2)

        C_impl = robot.coriolis_matrix(q, qd)
        tau_cor_impl = C_impl @ qd

        def B_of_q(q_):
            return robot.inertia_matrix(q_)

        dB_dq = jacfwd(B_of_q)(q)

        term1 = jnp.einsum("ijk,j,k->i", dB_dq, qd, qd)
        term2 = jnp.einsum("jki,j,k->i", dB_dq, qd, qd)
        tau_cor = term1 - 0.5 * term2

        assert_allclose(tau_cor_impl, tau_cor, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("num_segments", [1, 2, 3])
def test_coriolis_force_matches_kinetic_energy_autograd(num_segments: int):
    robot = build_varied_basis_gvs(num_segments=num_segments)
    key = jax.random.PRNGKey(10)
    key_q, key_qd = jax.random.split(key)
    q_keys = jax.random.split(key_q, NUM_RANDOM_SAMPLES)
    qd_keys = jax.random.split(key_qd, NUM_RANDOM_SAMPLES)

    dT_dq = jax.grad(robot.kinetic_energy, argnums=0)
    dT_dqd = jax.grad(robot.kinetic_energy, argnums=1)

    for q_key, qd_key in zip(q_keys, qd_keys):
        q = random_q(robot, q_key, scale=0.05)
        qd = random_q(robot, qd_key, scale=0.2)

        tau_cor_impl = robot.coriolis_matrix(q, qd) @ qd

        grad_T_q = dT_dq(q, qd)
        jac_T_q = jacfwd(lambda qq, qd_current=qd: dT_dqd(qq, qd_current))(q)
        tau_cor_autograd = jac_T_q @ qd - grad_T_q

        assert_allclose(tau_cor_impl, tau_cor_autograd, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("num_segments", [1, 2, 3])
def test_gravity_matches_potential_gradient(num_segments: int):
    robot = build_varied_basis_gvs(num_segments=num_segments)
    key = jax.random.PRNGKey(8)

    for q_key in jax.random.split(key, NUM_RANDOM_SAMPLES):
        q = random_q(robot, q_key, scale=0.05)
        G = robot.gravitational_force(q)
        dU_G_dq = jacfwd(robot.gravitational_energy)(q)
        print("q:\n", q)
        print("G:\n", G)
        print("dU_G_dq:\n", dU_G_dq)

        assert_allclose(G, dU_G_dq, rtol=RTOL, atol=ATOL)


def test_gvs_gravitational_energy_gradient_matches_force() -> None:
    robot = build_varied_basis_gvs(num_segments=1)
    q = random_q(robot, jax.random.PRNGKey(313), scale=0.02)

    dU_dq = jax.grad(lambda q_: robot.gravitational_energy(q_))(q)

    assert_allclose(dU_dq, robot.gravitational_force(q), rtol=RTOL, atol=ATOL)


def test_rotated_fixed_base_gravity_matches_raw_potential_gradient() -> None:
    robot = build_varied_basis_gvs(num_segments=1).with_fixed_base_pose(
        jnp.array([0.0, 2**-0.5, 0.0, 2**-0.5, 0.03, -0.02, 0.01])
    )
    q = random_q(robot, jax.random.PRNGKey(314), scale=0.02)

    dU_dq = jax.grad(robot._gravitational_energy)(q)

    assert_allclose(dU_dq, robot.gravitational_force(q), rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("num_segments", [1, 2, 3])
def test_forward_dynamics_matches_manual_computation(num_segments: int) -> None:
    robot = build_varied_basis_gvs(num_segments=num_segments)
    key = jax.random.PRNGKey(123 + num_segments)

    for _ in range(NUM_RANDOM_SAMPLES):
        key, key_q = jax.random.split(key)
        q = random_q(robot, key_q, scale=0.05)

        key, key_qd = jax.random.split(key)
        qd = random_q(robot, key_qd, scale=0.05)

        key, key_u = jax.random.split(key)
        u = random_q(robot, key_u, scale=0.02)

        key, key_tau = jax.random.split(key)
        tau_ext = random_q(robot, key_tau, scale=0.03)

        y = jnp.concatenate([q, qd])
        yd = robot.forward_dynamics(0.0, y, (u, tau_ext))

        B = robot.inertia_matrix(q)
        C = robot.coriolis_matrix(q, qd)
        G = robot.gravitational_force(q)
        D = robot.damping_matrix(q)
        tau_el = robot.elastic_force(q)
        tau_u = robot.actuation_force(q, u)

        qdd_expected = jnp.linalg.solve(
            B, tau_u + tau_ext - C @ qd - G - tau_el - D @ qd
        )
        yd_expected = jnp.concatenate([qd, qdd_expected])

        assert_allclose(yd, yd_expected, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("num_segments", [1, 3])
def test_integration_kinematics_matches_existing_batched_path(
    num_segments: int,
) -> None:
    robot = build_varied_basis_gvs(num_segments=num_segments)
    key_q, key_qd = jax.random.split(jax.random.PRNGKey(6123))
    q = random_q(robot, key_q, scale=0.05)
    qd = random_q(robot, key_qd, scale=0.1)

    g_quads, J_quads, Jd_quads = robot.integration_kinematics(q, qd)
    weights = robot._inner_quadrature_weights()

    assert weights.shape[0] == num_segments
    assert g_quads.shape[:2] == weights.shape
    assert J_quads.shape[:2] == weights.shape
    assert Jd_quads.shape == J_quads.shape

    _, g_convective, J_convective, Jd_qd = robot._integration_kinematics(
        q, qd, convective_only_jd=True
    )
    assert_allclose(g_convective, g_quads, rtol=RTOL, atol=ATOL)
    assert_allclose(J_convective, J_quads, rtol=RTOL, atol=ATOL)
    assert_allclose(
        Jd_qd,
        jnp.einsum("...ij,j->...i", Jd_quads, qd),
        rtol=RTOL,
        atol=ATOL,
    )


@pytest.mark.parametrize("num_segments", [1, 3])
def test_dynamics_terms_match_public_matrices(
    num_segments: int,
) -> None:
    robot = build_varied_basis_gvs(num_segments=num_segments)
    dof = int(robot.num_internal_dofs)

    zero_q = jnp.zeros((dof,), dtype=jnp.float64)
    zero_qd = jnp.zeros((dof,), dtype=jnp.float64)
    key_q, key_qd = jax.random.split(jax.random.PRNGKey(6124))
    q_random = random_q(robot, key_q, scale=0.05)
    qd_random = random_q(robot, key_qd, scale=0.1)

    for q, qd in ((zero_q, zero_qd), (q_random, qd_random)):
        B, Cqd, G = robot.dynamics_terms(q, qd)
        C = robot.coriolis_matrix(q, qd)

        assert_allclose(B, robot.inertia_matrix(q), rtol=RTOL, atol=ATOL)
        assert_allclose(Cqd, C @ qd, rtol=RTOL, atol=ATOL)
        assert_allclose(G, robot.gravitational_force(q), rtol=RTOL, atol=ATOL)


def test_dynamics_terms_accepts_batched_inputs() -> None:
    robot = build_varied_basis_gvs(num_segments=3)
    key_q, key_qd = jax.random.split(jax.random.PRNGKey(6125))
    q = jax.random.normal(key_q, (3, robot.num_internal_dofs), dtype=jnp.float64) * 0.02
    qd = (
        jax.random.normal(key_qd, (3, robot.num_internal_dofs), dtype=jnp.float64)
        * 0.04
    )

    expected = jax.vmap(robot.dynamics_terms)(q, qd)
    actual = robot.dynamics_terms(q, qd, backend="jax")

    for actual_term, expected_term in zip(actual, expected, strict=True):
        assert_allclose(actual_term, expected_term, rtol=RTOL, atol=ATOL)


def test_execution_runtime_maps_follow_serial_active_coordinate_prefixes() -> None:
    robot = build_varied_basis_gvs(num_segments=3)
    expected_prefixes = jnp.cumsum(jnp.sum(robot.dofs_per_segment, axis=1))

    assert_allclose(robot.active_dofs_per_segment, expected_prefixes)
    for segment in range(robot.num_segments):
        for block, (local_to_global, global_to_local) in enumerate(
            (
                (robot.joint_local_to_global, robot.joint_global_to_local),
                (robot.link_local_to_global, robot.link_global_to_local),
            )
        ):
            dofs = int(robot.dofs_per_segment[segment, block])
            for local_column in range(robot.max_dof):
                global_column = int(local_to_global[segment, local_column])
                if local_column < dofs:
                    assert global_column >= 0
                    assert int(global_to_local[segment, global_column]) == local_column
                else:
                    assert global_column == -1


def test_heterogeneous_quadrature_padding_repeats_terminal_node() -> None:
    robot = build_varied_basis_gvs(num_segments=3)

    for segment, num_points in enumerate(
        onp.asarray(robot.num_integration_points, dtype=int)
    ):
        padded_points = robot.integration_points[segment, num_points - 1 :]
        padded_widths = robot.cell_widths[segment, num_points - 1 :]

        assert_allclose(
            padded_points,
            jnp.full_like(padded_points, padded_points[0]),
            rtol=0.0,
            atol=0.0,
        )
        assert_allclose(
            padded_widths,
            jnp.zeros_like(padded_widths),
            rtol=0.0,
            atol=0.0,
        )
        assert bool(jnp.all(jnp.diff(robot.integration_points[segment]) >= 0.0))


def test_cached_dynamics_operands_reconstruct_dense_model_data() -> None:
    robots = (
        build_varied_basis_gvs(num_segments=3),
        build_constant_strain_gvs(
            num_segments=2,
            max_dof=8,
            scale_rotational_basis_by_length=True,
        ),
    )

    for robot in robots:
        expected_z1 = robot.B_Z1
        expected_z2 = robot.B_Z2
        if robot.scale_rotational_basis_by_length:
            scales = robot.segment_lengths[:, None, None, None]
            expected_z1 = expected_z1.at[:, :, :3].divide(scales)
            expected_z2 = expected_z2.at[:, :, :3].divide(scales)

        row_selectors = jax.nn.one_hot(
            robot.link_basis_rows, 6, dtype=robot.B_Z1.dtype
        ).transpose(0, 2, 1)
        reconstructed_z1 = (
            robot.scaled_B_Z1_values[:, :, None, :] * row_selectors[:, None, :, :]
        )
        reconstructed_z2 = (
            robot.scaled_B_Z2_values[:, :, None, :] * row_selectors[:, None, :, :]
        )

        assert_allclose(reconstructed_z1, expected_z1, rtol=0.0, atol=0.0)
        assert_allclose(reconstructed_z2, expected_z2, rtol=0.0, atol=0.0)
        assert_allclose(
            robot.cell_widths,
            robot.integration_points[:, 1:] - robot.integration_points[:, :-1],
            rtol=0.0,
            atol=0.0,
        )
        assert_allclose(
            robot.inner_mass_diagonals,
            jnp.diagonal(robot.inner_mass_matrices, axis1=-2, axis2=-1),
            rtol=0.0,
            atol=0.0,
        )
        assert_allclose(
            robot.inner_weighted_mass_diagonals,
            robot.inner_integration_weights[..., None] * robot.inner_mass_diagonals,
            rtol=0.0,
            atol=0.0,
        )
        assert_allclose(
            robot.gravity_base,
            se3.adjoint_inverse(robot.g0) @ robot.g,
            rtol=RTOL,
            atol=ATOL,
        )


def test_cached_constant_matrices_refresh_after_update_params() -> None:
    selector_per_segment = (False, False, True, True, False, False)
    robot = build_constant_strain_gvs(
        num_segments=2,
        selector_per_segment=selector_per_segment,
        max_dof=6,
    )

    section = robot.params._pack(robot.structure).link.cross_section.replace(
        coefficients=0.022
        * jnp.ones_like(
            robot.params._pack(robot.structure).link.cross_section.coefficients
        )
    )
    geometry_updated = robot.update_link_params(
        density=900.0 * jnp.ones_like(robot.segment_length),
        cross_section_coefficients=(section).coefficients,
    )
    updated = geometry_updated.with_isotropic_material(
        IsotropicMaterialParams(
            young_modulus=1.25e6 * jnp.ones_like(robot.segment_length),
            shear_modulus=(1.25e6 / 2.9) * jnp.ones_like(robot.segment_length),
            material_damping_coefficient=2.0 * jnp.ones_like(robot.segment_length),
        )
    )

    assert (
        updated.structure.segments[0].link.cross_section_geometry
        == robot.structure.segments[0].link.cross_section_geometry
    )
    assert not hasattr(updated.structure.segments[0].link, "E")
    assert not hasattr(updated.structure.segments[0].link, "r_i")
    assert updated.K_full.shape == robot.K_full.shape
    assert updated.D_full.shape == robot.D_full.shape
    assert_allclose(
        updated.active_dof_map_blocks,
        updated.active_dof_map.reshape(
            updated.num_segments, 2, updated.max_dof, updated.num_internal_dofs
        ),
        rtol=RTOL,
        atol=ATOL,
    )
    assert_allclose(
        updated.inner_integration_weights,
        updated.integration_weights[:, 1 : updated.max_num_integration_points - 1]
        * updated.segment_length[:, None],
        rtol=RTOL,
        atol=ATOL,
    )
    assert_allclose(
        updated.inner_mass_matrices,
        updated.mass_matrices[:, 1 : updated.max_num_integration_points - 1],
        rtol=RTOL,
        atol=ATOL,
    )
    assert_allclose(
        updated.inner_mass_diagonals,
        jnp.diagonal(updated.inner_mass_matrices, axis1=-2, axis2=-1),
        rtol=RTOL,
        atol=ATOL,
    )
    assert_allclose(
        updated.gravity_base,
        se3.adjoint_inverse(updated.g0) @ updated.g,
        rtol=RTOL,
        atol=ATOL,
    )
    assert not jnp.isnan(updated.K_full).any()
    assert not jnp.isnan(updated.D_full).any()


def test_active_dof_map_creation_matches_joint_and_link_dofs() -> None:
    robot = build_varied_basis_gvs(num_segments=3)

    active_indices: list[int] = []
    row = 0
    for dof_joint, dof_link in onp.asarray(robot.dofs_per_segment, dtype=int):
        active_indices.extend(range(row, row + dof_joint))
        row += robot.max_dof
        active_indices.extend(range(row, row + dof_link))
        row += robot.max_dof

    expected_map = expected_selection_basis(
        int(robot.num_padded_dofs), tuple(active_indices)
    )
    expected_blocks = expected_map.reshape(
        robot.num_segments, 2, robot.max_dof, robot.num_internal_dofs
    )

    assert robot.active_dof_map.shape == (
        robot.num_padded_dofs,
        robot.num_internal_dofs,
    )
    assert int(robot.num_internal_dofs) == int(jnp.sum(robot.dofs_per_segment))
    assert_allclose(robot.active_dof_map, expected_map, rtol=0.0, atol=0.0)
    assert_allclose(robot.active_dof_map_blocks, expected_blocks, rtol=0.0, atol=0.0)
    assert_allclose(
        robot.active_dof_map.T @ robot.active_dof_map,
        jnp.eye(robot.num_internal_dofs),
        rtol=0.0,
        atol=0.0,
    )


def test_rotational_strain_basis_length_scaling_matches_unscaled_coordinates() -> None:
    length = 0.37
    unscaled = build_constant_strain_gvs(
        num_segments=1,
        max_dof=6,
        segment_length=length,
        scale_rotational_basis_by_length=False,
    )
    scaled = build_constant_strain_gvs(
        num_segments=1,
        max_dof=6,
        segment_length=length,
        scale_rotational_basis_by_length=True,
    )

    B_Z1 = jnp.arange(1.0, 37.0, dtype=jnp.float64).reshape(6, 6)
    B_Z2 = B_Z1 + 50.0
    B_Z1_scaled, B_Z2_scaled = scaled._scaled_link_basis_pair(length, B_Z1, B_Z2)
    B_Z1_unscaled, B_Z2_unscaled = unscaled._scaled_link_basis_pair(length, B_Z1, B_Z2)

    assert_allclose(B_Z1_unscaled, B_Z1, rtol=0.0, atol=0.0)
    assert_allclose(B_Z2_unscaled, B_Z2, rtol=0.0, atol=0.0)
    assert_allclose(B_Z1_scaled[:3], B_Z1[:3] / length, rtol=RTOL, atol=ATOL)
    assert_allclose(B_Z2_scaled[:3], B_Z2[:3] / length, rtol=RTOL, atol=ATOL)
    assert_allclose(B_Z1_scaled[3:], B_Z1[3:], rtol=0.0, atol=0.0)
    assert_allclose(B_Z2_scaled[3:], B_Z2[3:], rtol=0.0, atol=0.0)

    q_scaled = jnp.array([0.08, -0.04, 0.03, 0.015, -0.01, 0.02])
    qd_scaled = jnp.array([-0.03, 0.05, 0.02, 0.04, -0.02, 0.01])
    coordinate_map = jnp.diag(jnp.array([1 / length] * 3 + [1.0] * 3))
    q_unscaled = coordinate_map @ q_scaled
    qd_unscaled = coordinate_map @ qd_scaled

    for s in sample_arc_lengths(scaled):
        g_scaled = scaled.forward_kinematics(q_scaled, float(s))
        g_unscaled = unscaled.forward_kinematics(q_unscaled, float(s))
        assert_allclose(g_scaled, g_unscaled, rtol=RTOL, atol=ATOL)

        J_scaled = scaled.jacobian_bodyframe(q_scaled, float(s))
        J_unscaled = unscaled.jacobian_bodyframe(q_unscaled, float(s))
        assert_allclose(J_scaled, J_unscaled @ coordinate_map, rtol=RTOL, atol=ATOL)

        Ji_scaled = scaled.jacobian_inertialframe(q_scaled, float(s))
        Ji_unscaled = unscaled.jacobian_inertialframe(q_unscaled, float(s))
        assert_allclose(Ji_scaled, Ji_unscaled @ coordinate_map, rtol=RTOL, atol=ATOL)

        J_scaled, Jd_scaled = scaled.jacobian_and_time_derivative_bodyframe(
            q_scaled, qd_scaled, float(s)
        )
        J_unscaled, Jd_unscaled = unscaled.jacobian_and_time_derivative_bodyframe(
            q_unscaled, qd_unscaled, float(s)
        )
        assert_allclose(J_scaled, J_unscaled @ coordinate_map, rtol=RTOL, atol=ATOL)
        assert_allclose(Jd_scaled, Jd_unscaled @ coordinate_map, rtol=RTOL, atol=ATOL)

        Ji_scaled, Jid_scaled = scaled.jacobian_and_time_derivative_inertialframe(
            q_scaled, qd_scaled, float(s)
        )
        Ji_unscaled, Jid_unscaled = unscaled.jacobian_and_time_derivative_inertialframe(
            q_unscaled, qd_unscaled, float(s)
        )
        assert_allclose(Ji_scaled, Ji_unscaled @ coordinate_map, rtol=RTOL, atol=ATOL)
        assert_allclose(Jid_scaled, Jid_unscaled @ coordinate_map, rtol=RTOL, atol=ATOL)

        gs_scaled = scaled.forward_kinematics_arc_length_derivative(q_scaled, float(s))
        gs_unscaled = unscaled.forward_kinematics_arc_length_derivative(
            q_unscaled, float(s)
        )
        assert_allclose(gs_scaled, gs_unscaled, rtol=RTOL, atol=ATOL)

        J_scaled, Js_scaled = scaled.jacobian_and_arc_length_derivative_bodyframe(
            q_scaled, float(s)
        )
        J_unscaled, Js_unscaled = unscaled.jacobian_and_arc_length_derivative_bodyframe(
            q_unscaled, float(s)
        )
        assert_allclose(J_scaled, J_unscaled @ coordinate_map, rtol=RTOL, atol=ATOL)
        assert_allclose(Js_scaled, Js_unscaled @ coordinate_map, rtol=RTOL, atol=ATOL)

        Ji_scaled, Jis_scaled = scaled.jacobian_and_arc_length_derivative_inertialframe(
            q_scaled, float(s)
        )
        Ji_unscaled, Jis_unscaled = (
            unscaled.jacobian_and_arc_length_derivative_inertialframe(
                q_unscaled, float(s)
            )
        )
        assert_allclose(Ji_scaled, Ji_unscaled @ coordinate_map, rtol=RTOL, atol=ATOL)
        assert_allclose(Jis_scaled, Jis_unscaled @ coordinate_map, rtol=RTOL, atol=ATOL)

    assert_allclose(
        scaled.forward_kinematics_tips(q_scaled),
        unscaled.forward_kinematics_tips(q_unscaled),
        rtol=RTOL,
        atol=ATOL,
    )
    assert_allclose(
        scaled.jacobian_tips(q_scaled),
        unscaled.jacobian_tips(q_unscaled) @ coordinate_map,
        rtol=RTOL,
        atol=ATOL,
    )

    g_scaled, J_scaled, Jd_scaled = scaled.integration_kinematics(q_scaled, qd_scaled)
    g_unscaled, J_unscaled, Jd_unscaled = unscaled.integration_kinematics(
        q_unscaled, qd_unscaled
    )
    assert_allclose(g_scaled, g_unscaled, rtol=RTOL, atol=ATOL)
    assert_allclose(J_scaled, J_unscaled @ coordinate_map, rtol=RTOL, atol=ATOL)
    assert_allclose(Jd_scaled, Jd_unscaled @ coordinate_map, rtol=RTOL, atol=ATOL)

    dynamics_scaled = scaled.dynamics_terms(q_scaled, qd_scaled)
    dynamics_unscaled = unscaled.dynamics_terms(q_unscaled, qd_unscaled)
    assert_allclose(
        dynamics_scaled[0],
        coordinate_map.T @ dynamics_unscaled[0] @ coordinate_map,
        rtol=RTOL,
        atol=ATOL,
    )
    assert_allclose(
        dynamics_scaled[1],
        coordinate_map.T @ dynamics_unscaled[1],
        rtol=RTOL,
        atol=ATOL,
    )
    assert_allclose(
        dynamics_scaled[2],
        coordinate_map.T @ dynamics_unscaled[2],
        rtol=RTOL,
        atol=ATOL,
    )

    assert_allclose(
        scaled.stiffness_matrix(),
        coordinate_map.T @ unscaled.stiffness_matrix() @ coordinate_map,
        rtol=RTOL,
        atol=ATOL,
    )
    assert_allclose(
        scaled.damping_matrix(q_scaled),
        coordinate_map.T @ unscaled.damping_matrix(q_unscaled) @ coordinate_map,
        rtol=RTOL,
        atol=ATOL,
    )


@pytest.mark.parametrize(
    "basis_type",
    ("monomial", "legendre", "chebyshev", "fourier", "gaussian", "imq"),
)
@pytest.mark.memory_intensive
def test_scaled_rotational_basis_batched_partial_cells_match_scalar_paths(
    basis_type: str,
) -> None:
    """Guard batched partial cells for every rotational strain-basis family."""

    length = 0.37
    segment = GVSSegment(
        link=LinkSpec.circular(
            young_modulus=1e6,
            shear_modulus=1e6 / 3.0,
            density=1000.0,
            material_damping_coefficient=0.0,
            length=length,
            radius=0.02,
            reference_strain=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        ),
        joint=JointSpec(type="fixed"),
        strain_parameterization=FixedBasisStrainParameterization(
            family=basis_type, components=("kappa_x",), order=1
        ),
        num_gauss_points=5,
    )
    robot = GVS.from_segments(
        [segment],
        max_dof=8,
        scale_rotational_basis_by_length=True,
    )
    q = jnp.linspace(-0.07, 0.08, robot.num_internal_dofs, dtype=jnp.float64)
    qd = jnp.linspace(0.05, -0.04, robot.num_internal_dofs, dtype=jnp.float64)
    samples = jnp.array(
        [0.031, length, 0.0, 0.211, 0.031, length - 1e-7],
        dtype=jnp.float64,
    )

    expected_poses = jnp.stack([robot.forward_kinematics(q, s) for s in samples])
    expected_body_jacobians = jnp.stack(
        [robot.jacobian_bodyframe(q, s) for s in samples]
    )
    expected_inertial_jacobians = jnp.stack(
        [robot.jacobian_inertialframe(q, s) for s in samples]
    )
    expected_body_terms = tuple(
        jnp.stack(values)
        for values in zip(
            *[robot.jacobian_and_time_derivative_bodyframe(q, qd, s) for s in samples],
            strict=True,
        )
    )
    expected_inertial_terms = tuple(
        jnp.stack(values)
        for values in zip(
            *[
                robot.jacobian_and_time_derivative_inertialframe(q, qd, s)
                for s in samples
            ],
            strict=True,
        )
    )

    assert robot.max_dof > robot.num_internal_dofs
    assert_allclose(
        robot.forward_kinematics_abscissa_batched(q, samples),
        expected_poses,
        rtol=RTOL,
        atol=ATOL,
    )
    assert_allclose(
        robot.jacobian_bodyframe_abscissa_batched(q, samples),
        expected_body_jacobians,
        rtol=RTOL,
        atol=ATOL,
    )
    assert_allclose(
        robot.jacobian_inertialframe_abscissa_batched(q, samples),
        expected_inertial_jacobians,
        rtol=RTOL,
        atol=ATOL,
    )
    actual_body_terms = robot.jacobian_and_time_derivative_bodyframe_abscissa_batched(
        q, qd, samples
    )
    actual_inertial_terms = (
        robot.jacobian_and_time_derivative_inertialframe_abscissa_batched(
            q, qd, samples
        )
    )
    for actual, expected in zip(actual_body_terms, expected_body_terms, strict=True):
        assert_allclose(actual, expected, rtol=RTOL, atol=ATOL)
    for actual, expected in zip(
        actual_inertial_terms, expected_inertial_terms, strict=True
    ):
        assert_allclose(actual, expected, rtol=RTOL, atol=ATOL)


def test_scaled_compact_basis_tracks_dynamic_segment_length_updates() -> None:
    robot = build_constant_strain_gvs(
        num_segments=2,
        max_dof=8,
        segment_length=0.2,
        scale_rotational_basis_by_length=True,
    )
    updated_lengths = jnp.array([0.15, 0.32], dtype=robot.segment_lengths.dtype)
    updated_params = robot.params.replace(
        segments=tuple(
            segment.replace(link=segment.link.replace(length=(updated_lengths)[i]))
            for i, segment in enumerate(robot.params.segments)
        )
    )
    updated = robot.with_params(updated_params)

    rotational_columns = (robot.link_basis_rows >= 0) & (robot.link_basis_rows < 3)
    length_ratio = robot.segment_lengths[:, None, None] / updated_lengths[:, None, None]
    for original_values, updated_values in (
        (robot.scaled_B_Z1_values, updated.scaled_B_Z1_values),
        (robot.scaled_B_Z2_values, updated.scaled_B_Z2_values),
    ):
        expected_values = jnp.where(
            rotational_columns[:, None, :],
            original_values * length_ratio,
            original_values,
        )
        assert_allclose(updated_values, expected_values, rtol=RTOL, atol=ATOL)
        assert not jnp.allclose(updated_values, original_values)

    trace_count = {"value": 0}

    @eqx.filter_jit
    def compiled_compact_basis(current_params):
        trace_count["value"] += 1
        current = robot.with_params(current_params)
        return (
            current.segment_lengths,
            current.scaled_B_Z1_values,
            current.scaled_B_Z2_values,
        )

    compiled_compact_basis(robot.params)
    actual = compiled_compact_basis(updated_params)

    assert trace_count["value"] == 1
    for actual_array, expected_array in zip(
        actual,
        (
            updated.segment_lengths,
            updated.scaled_B_Z1_values,
            updated.scaled_B_Z2_values,
        ),
        strict=True,
    ):
        assert_allclose(actual_array, expected_array, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("num_segments", [1, 2])
def test_strain_basis_consistency_kinematics_jacobians_and_dynamics(
    num_segments: int,
) -> None:
    selector_per_segment = (False, False, True, True, False, False)
    full, reduced, B = build_full_and_reduced_constant_strain_gvs(
        num_segments, selector_per_segment
    )

    key = jax.random.PRNGKey(202)
    key_q, key_qd, key_u = jax.random.split(key, 3)
    q_small = random_q(reduced, key_q, scale=0.05)
    qd_small = random_q(reduced, key_qd, scale=0.1)
    u_small = random_q(reduced, key_u, scale=0.2)
    q_full = B @ q_small
    qd_full = B @ qd_small
    u_full = B @ u_small

    s_points = sample_arc_lengths(full)
    for s in s_points:
        g_small = reduced.forward_kinematics(q_small, float(s))
        g_full = full.forward_kinematics(q_full, float(s))
        assert_allclose(g_full, g_small, rtol=RTOL, atol=ATOL)

        Jb_small = reduced.jacobian_bodyframe(q_small, float(s))
        Jb_full = full.jacobian_bodyframe(q_full, float(s))
        assert_allclose(Jb_full @ B, Jb_small, rtol=RTOL, atol=ATOL)

        Ji_small = reduced.jacobian_inertialframe(q_small, float(s))
        Ji_full = full.jacobian_inertialframe(q_full, float(s))
        assert_allclose(Ji_full @ B, Ji_small, rtol=RTOL, atol=ATOL)

        J_small, Jd_small = reduced.jacobian_and_time_derivative_bodyframe(
            q_small, qd_small, float(s)
        )
        J_full, Jd_full = full.jacobian_and_time_derivative_bodyframe(
            q_full, qd_full, float(s)
        )
        assert_allclose(J_full @ B, J_small, rtol=RTOL, atol=ATOL)
        assert_allclose(Jd_full @ B, Jd_small, rtol=RTOL, atol=ATOL)

    B_full = full.inertia_matrix(q_full)
    B_small = reduced.inertia_matrix(q_small)
    assert_allclose(B.T @ B_full @ B, B_small, rtol=RTOL, atol=ATOL)

    C_full = full.coriolis_matrix(q_full, qd_full)
    C_small = reduced.coriolis_matrix(q_small, qd_small)
    assert_allclose(B.T @ C_full @ B, C_small, rtol=RTOL, atol=ATOL)

    G_full = full.gravitational_force(q_full)
    G_small = reduced.gravitational_force(q_small)
    assert_allclose(B.T @ G_full, G_small, rtol=RTOL, atol=ATOL)

    K_full = full.stiffness_matrix()
    K_small = reduced.stiffness_matrix()
    assert_allclose(B.T @ K_full @ B, K_small, rtol=RTOL, atol=ATOL)

    D_full = full.damping_matrix(q_full)
    D_small = reduced.damping_matrix(q_small)
    assert_allclose(B.T @ D_full @ B, D_small, rtol=RTOL, atol=ATOL)

    tau_u_full = full.actuation_force(q_full, u_full)
    tau_u_small = reduced.actuation_force(q_small, u_small)
    assert_allclose(B.T @ tau_u_full, tau_u_small, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("num_segments", [1, 2, 3])
def test_gvs_pcs_coherence(num_segments: int) -> None:
    _assert_gvs_pcs_coherence(num_segments)


@pytest.mark.parametrize("num_segments", [1, 2, 3])
def test_constant_strain_material_damping_matches_pcs(num_segments: int) -> None:
    material_damping_coefficient = 17.5
    robot_gvs, robot_pcs = build_matched_gvs_pcs(
        num_segments=num_segments,
        material_damping_coefficient=material_damping_coefficient,
    )
    q = jnp.zeros((robot_gvs.num_internal_dofs,), dtype=jnp.float64)

    link_block_indices = []
    for i in range(num_segments):
        block_start = (2 * i + 1) * robot_gvs.max_dof
        link_block_indices.extend(range(block_start, block_start + 6))
    link_block_indices = jnp.asarray(link_block_indices)
    D_gvs_link_full = robot_gvs.D_full[
        link_block_indices[:, None], link_block_indices[None, :]
    ]

    assert_allclose(D_gvs_link_full, robot_pcs.D_full, rtol=RTOL, atol=ATOL)
    assert_allclose(
        robot_gvs.damping_matrix(q),
        robot_pcs.damping_matrix(q),
        rtol=RTOL,
        atol=ATOL,
    )


@pytest.mark.memory_intensive
@pytest.mark.parametrize("num_segments", [1, 2, 3])
def test_forward_mode_automatic_differentiability_at_zero_configuration(
    num_segments: int,
) -> None:
    robot = build_varied_basis_gvs(num_segments=num_segments)
    dof = int(robot.num_internal_dofs)
    q = jnp.zeros((dof,), dtype=jnp.float64)
    qd = jnp.zeros((dof,), dtype=jnp.float64)
    y = jnp.concatenate([q, qd])
    u = jnp.zeros((robot.num_actuators,), dtype=jnp.float64)
    s = float(robot.segment_end_positions[-1])

    dg_dq = jacfwd(robot.forward_kinematics, argnums=0)(q, s)
    dJ_bodyframe_dq = jacfwd(robot.jacobian_bodyframe, argnums=0)(q, s)
    dJ_inertialframe_dq = jacfwd(robot.jacobian_inertialframe, argnums=0)(q, s)
    _, dJd_bodyframe_dq = jacfwd(
        robot.jacobian_and_time_derivative_bodyframe, argnums=0
    )(q, qd, s)
    _, dJd_bodyframe_dqd = jacfwd(
        robot.jacobian_and_time_derivative_bodyframe, argnums=1
    )(q, qd, s)
    _, dJd_inertialframe_dq = jacfwd(
        robot.jacobian_and_time_derivative_inertialframe, argnums=0
    )(q, qd, s)
    _, dJd_inertialframe_dqd = jacfwd(
        robot.jacobian_and_time_derivative_inertialframe, argnums=1
    )(q, qd, s)
    dB_dq = jacfwd(robot.inertia_matrix)(q)
    dC_dq = jacfwd(robot.coriolis_matrix, argnums=0)(q, qd)
    dC_dqd = jacfwd(robot.coriolis_matrix, argnums=1)(q, qd)
    dG_dq = jacfwd(robot.gravitational_force)(q)
    dtau_el_dq = jacfwd(robot.elastic_force)(q)
    dtau_u_dq = jacfwd(robot.actuation_force, argnums=0)(q, u)
    dtau_u_du = jacfwd(robot.actuation_force, argnums=1)(q, u)
    dy_dy = jacfwd(robot.forward_dynamics, argnums=1)(0.0, y, (u,))
    (dy_du,) = jacfwd(robot.forward_dynamics, argnums=2)(0.0, y, (u,))

    assert not jnp.isnan(dg_dq).any(), "Found NaN in forward-mode of forward kinematics"
    assert not jnp.isnan(dJ_bodyframe_dq).any(), (
        "Found NaN in forward-mode of bodyframe Jacobian"
    )
    assert not jnp.isnan(dJ_inertialframe_dq).any(), (
        "Found NaN in forward-mode of inertialframe Jacobian"
    )
    assert not jnp.isnan(dJd_bodyframe_dq).any(), (
        "Found NaN in forward-mode of bodyframe Jacobian time derivative"
    )
    assert not jnp.isnan(dJd_bodyframe_dqd).any(), (
        "Found NaN in forward-mode of bodyframe Jacobian time derivative w.r.t. qd"
    )
    assert not jnp.isnan(dJd_inertialframe_dq).any(), (
        "Found NaN in forward-mode of inertialframe Jacobian time derivative w.r.t. q"
    )
    assert not jnp.isnan(dJd_inertialframe_dqd).any(), (
        "Found NaN in forward-mode of inertialframe Jacobian time derivative w.r.t. qd"
    )
    assert not jnp.isnan(dB_dq).any(), "Found NaN in forward-mode of inertia matrix"
    assert not jnp.isnan(dC_dq).any(), (
        "Found NaN in forward-mode of coriolis matrix (dC/dq)"
    )
    assert not jnp.isnan(dC_dqd).any(), (
        "Found NaN in forward-mode of coriolis matrix (dC/dqd)"
    )
    assert not jnp.isnan(dG_dq).any(), (
        "Found NaN in forward-mode of gravitational force"
    )
    assert not jnp.isnan(dtau_el_dq).any(), "Found NaN in forward-mode of elastic force"
    assert not jnp.isnan(dtau_u_dq).any(), (
        "Found NaN in forward-mode of actuation force (dTau/du)"
    )
    assert not jnp.isnan(dtau_u_du).any(), (
        "Found NaN in forward-mode of actuation force (dTau/du)"
    )
    assert not jnp.isnan(dy_dy).any(), (
        "Found NaN in forward-mode of forward dynamics (dy/dy)"
    )
    assert not jnp.isnan(dy_du).any(), (
        "Found NaN in forward-mode of forward dynamics (dy/du)"
    )

    # test differentiability of the energy functions at zero configuration
    dT_dq = jacfwd(robot.kinetic_energy, argnums=0)(q, qd)
    dT_dqd = jacfwd(robot.kinetic_energy, argnums=1)(q, qd)
    dU_G_dq = jacfwd(robot.gravitational_energy)(q)
    dU_dq = jacfwd(robot.potential_energy)(q)
    dE_dq = jacfwd(robot.total_energy, argnums=0)(q, qd)
    dE_dqd = jacfwd(robot.total_energy, argnums=1)(q, qd)

    assert not jnp.isnan(dT_dq).any(), "dT/dq contains NaN!"
    assert not jnp.isnan(dT_dqd).any(), "dT/dqd contains NaN!"
    assert not jnp.isnan(dU_G_dq).any(), "dU_G/dq contains NaN!"
    assert not jnp.isnan(dU_dq).any(), "dU/dq contains NaN!"
    assert not jnp.isnan(dE_dq).any(), "dE/dq contains NaN!"
    assert not jnp.isnan(dE_dqd).any(), "dE/dqd contains NaN!"


@pytest.mark.memory_intensive
@pytest.mark.parametrize("num_segments", [1, 2, 3])
def test_reverse_mode_automatic_differentiability_at_zero_configuration(
    num_segments: int,
) -> None:
    robot = build_varied_basis_gvs(num_segments=num_segments)
    dof = int(robot.num_internal_dofs)
    q = jnp.zeros((dof,), dtype=jnp.float64)
    qd = jnp.zeros((dof,), dtype=jnp.float64)
    y = jnp.concatenate([q, qd])
    u = jnp.zeros((robot.num_actuators,), dtype=jnp.float64)
    s = float(robot.segment_end_positions[-1])

    dg_dq = jacrev(robot.forward_kinematics, argnums=0)(q, s)
    dJ_bodyframe_dq = jacrev(robot.jacobian_bodyframe, argnums=0)(q, s)
    dJ_inertialframe_dq = jacrev(robot.jacobian_inertialframe, argnums=0)(q, s)
    _, dJd_bodyframe_dq = jacrev(
        robot.jacobian_and_time_derivative_bodyframe, argnums=0
    )(q, qd, s)
    _, dJd_bodyframe_dqd = jacrev(
        robot.jacobian_and_time_derivative_bodyframe, argnums=1
    )(q, qd, s)
    _, dJd_inertialframe_dq = jacrev(
        robot.jacobian_and_time_derivative_inertialframe, argnums=0
    )(q, qd, s)
    _, dJd_inertialframe_dqd = jacrev(
        robot.jacobian_and_time_derivative_inertialframe, argnums=1
    )(q, qd, s)
    dB_dq = jacrev(robot.inertia_matrix)(q)
    dC_dq = jacrev(robot.coriolis_matrix, argnums=0)(q, qd)
    dC_dqd = jacrev(robot.coriolis_matrix, argnums=1)(q, qd)
    dG_dq = jacrev(robot.gravitational_force)(q)
    dtau_el_dq = jacrev(robot.elastic_force)(q)
    dtau_u_dq = jacrev(robot.actuation_force, argnums=0)(q, u)
    dtau_u_du = jacrev(robot.actuation_force, argnums=1)(q, u)
    dy_dy = jacrev(robot.forward_dynamics, argnums=1)(0.0, y, (u,))
    (dy_du,) = jacrev(robot.forward_dynamics, argnums=2)(0.0, y, (u,))

    assert not jnp.isnan(dg_dq).any(), "Found NaN in reverse-mode of forward kinematics"
    assert not jnp.isnan(dJ_bodyframe_dq).any(), (
        "Found NaN in reverse-mode of bodyframe Jacobian"
    )
    assert not jnp.isnan(dJ_inertialframe_dq).any(), (
        "Found NaN in reverse-mode of inertialframe Jacobian"
    )
    assert not jnp.isnan(dJd_bodyframe_dq).any(), (
        "Found NaN in reverse-mode of bodyframe Jacobian time derivative"
    )
    assert not jnp.isnan(dJd_bodyframe_dqd).any(), (
        "Found NaN in reverse-mode of bodyframe Jacobian time derivative w.r.t. qd"
    )
    assert not jnp.isnan(dJd_inertialframe_dq).any(), (
        "Found NaN in reverse-mode of inertialframe Jacobian time derivative"
    )
    assert not jnp.isnan(dJd_inertialframe_dqd).any(), (
        "Found NaN in reverse-mode of inertialframe Jacobian time derivative w.r.t. qd"
    )
    assert not jnp.isnan(dB_dq).any(), "Found NaN in reverse-mode of inertia matrix"
    assert not jnp.isnan(dC_dq).any(), (
        "Found NaN in reverse-mode of coriolis matrix (dC/dq)"
    )
    assert not jnp.isnan(dC_dqd).any(), (
        "Found NaN in reverse-mode of coriolis matrix (dC/dqd)"
    )
    assert not jnp.isnan(dG_dq).any(), (
        "Found NaN in reverse-mode of gravitational force"
    )
    assert not jnp.isnan(dtau_el_dq).any(), "Found NaN in reverse-mode of elastic force"
    assert not jnp.isnan(dtau_u_dq).any(), (
        "Found NaN in reverse-mode of actuation force (dTau/du)"
    )
    assert not jnp.isnan(dtau_u_du).any(), (
        "Found NaN in reverse-mode of actuation force (dTau/du)"
    )
    assert not jnp.isnan(dy_dy).any(), (
        "Found NaN in reverse-mode of forward dynamics (dy/dy)"
    )
    assert not jnp.isnan(dy_du).any(), (
        "Found NaN in reverse-mode of forward dynamics (dy/du)"
    )

    # test differentiability of the energy functions at zero configuration
    dT_dq = jacrev(robot.kinetic_energy, argnums=0)(q, qd)
    dT_dqd = jacrev(robot.kinetic_energy, argnums=1)(q, qd)
    dU_G_dq = jacrev(robot.gravitational_energy)(q)
    dU_dq = jacrev(robot.potential_energy)(q)
    dE_dq = jacrev(robot.total_energy, argnums=0)(q, qd)
    dE_dqd = jacrev(robot.total_energy, argnums=1)(q, qd)

    assert not jnp.isnan(dT_dq).any(), "dT/dq contains NaN!"
    assert not jnp.isnan(dT_dqd).any(), "dT/dqd contains NaN!"
    assert not jnp.isnan(dU_G_dq).any(), "dU_G/dq contains NaN!"
    assert not jnp.isnan(dU_dq).any(), "dU/dq contains NaN!"
    assert not jnp.isnan(dE_dq).any(), "dE/dq contains NaN!"
    assert not jnp.isnan(dE_dqd).any(), "dE/dqd contains NaN!"


@pytest.mark.memory_intensive
@pytest.mark.parametrize("num_segments", [1])
def test_gvs_autodiff_checks(num_segments: int) -> None:
    robot = build_varied_basis_gvs(num_segments=num_segments)

    n = int(robot.num_internal_dofs)
    q = jnp.linspace(0.01, 0.01 * n, n, dtype=jnp.float64)
    qd = jnp.linspace(0.02, 0.02 * n, n, dtype=jnp.float64)
    s = jnp.sum(robot.length, dtype=jnp.float64) * 0.7

    def J_body(q_):
        return robot.jacobian_bodyframe(q_, s)

    _, Jd_dir = jax.jvp(J_body, (q,), (qd,))
    _, Jd_impl = robot.jacobian_and_time_derivative_bodyframe(q, qd, s)
    assert_allclose(Jd_impl, Jd_dir, rtol=RTOL, atol=ATOL)

    # 2) Translational block of inertial Jacobian matches jacobian of position
    def pos_fn(q_):
        return robot.forward_kinematics(q_, s)[:3, 3]

    Jpos_ad = jax.jacfwd(pos_fn)(q)  # shape (3, n)
    Ji_gvs = gvs_jacobian_inertialframe_from_body(robot, q, s)
    Jpos_impl = Ji_gvs[3:6, :]
    assert_allclose(Jpos_impl, Jpos_ad, rtol=RTOL, atol=ATOL)


if __name__ == "__main__":
    pytest.main([__file__, "-s"])


def _field_segment(field, *, length=0.3, points=5, joint=None):
    return GVSSegment(
        joint=JointSpec(type="fixed") if joint is None else joint,
        link=LinkSpec.circular(
            length=length,
            radius=0.02,
            density=1000.0,
            reference_strain=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            young_modulus=2000.0,
            shear_modulus=1000.0,
        ),
        strain_parameterization=field,
        num_gauss_points=points,
    )


def _field_robot(*segments, **kwargs):
    return GVS.from_segments(
        segments,
        backend="jax",
        base_pose=jnp.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
        **kwargs,
    )


@pytest.mark.parametrize(
    "kind", [SigmoidStrainParameterization, GaussianPulseStrainParameterization]
)
def test_fields_against_closed_form_derivatives(kind):
    field = kind(components=("sigma_z", "kappa_y"))
    q = jnp.array([0.3, 4.0, 0.4, -0.2, 3.0, 0.6])
    x = 0.25
    values, gradient = _sampling.linearize_strain(field, jnp.zeros(6), x, q)
    expected = onp.zeros(6)
    jacobian = onp.zeros((6, 6))
    for index, row in enumerate((5, 1)):
        amplitude, shape, center = onp.asarray(q[3 * index : 3 * index + 3])
        delta = x - center
        if kind is SigmoidStrainParameterization:
            value = 1 / (1 + onp.exp(shape * delta))
            derivatives = [
                value,
                -amplitude * delta * value * (1 - value),
                amplitude * shape * value * (1 - value),
            ]
        else:
            value = onp.exp(-(shape**2) * delta**2)
            derivatives = [
                value,
                -2 * amplitude * shape * delta**2 * value,
                2 * amplitude * shape**2 * delta * value,
            ]
        expected[row] = amplitude * value
        jacobian[row, 3 * index : 3 * index + 3] = derivatives
    assert_allclose(values, expected, atol=1e-14)
    assert_allclose(gradient, jacobian, atol=1e-14)
    qd = jnp.linspace(0.02, -0.03, q.size)
    motion = _sampling.evaluate_strain_motion(field, jnp.zeros(6), x, q, qd)
    eps = 1e-5
    difference = (
        _sampling.linearize_strain(field, jnp.zeros(6), x, q + eps * qd).jacobian
        - _sampling.linearize_strain(field, jnp.zeros(6), x, q - eps * qd).jacobian
    ) / (2 * eps)
    assert_allclose(motion.jacobian_rate, difference, atol=1e-10)
    assert field.coordinate_names[0] == "sigma_z.amplitude"
    assert field.num_coordinates == 6
    assert jnp.all(
        jnp.isfinite(jax.jacfwd(field.increment, argnums=1)(x, jnp.zeros_like(q)))
    )


def test_sum_and_magnus_motion_include_nonlinear_acceleration():
    field = SumStrainParameterization(
        FixedBasisStrainParameterization(components=("kappa_z",), order=0),
        SigmoidStrainParameterization(components=("kappa_y",)),
        GaussianPulseStrainParameterization(components=("kappa_z",)),
    )
    q = jnp.array([0.2, 0.3, 4.0, 0.4, -0.2, 3.0, 0.6])
    qd = jnp.linspace(-0.1, 0.2, q.size)
    reference = jnp.array([0.1, 0.0, 0.0, 1.0, 0.0, 0.0])
    assert field.coordinate_names[1] == "1.kappa_y.amplitude"
    assert_allclose(
        _sampling.evaluate_strain(field, reference, 0.3, q),
        reference + field.increment(0.3, q),
    )

    def twist(q):
        return _magnus.magnus_value(
            0.07,
            _sampling.evaluate_strain(field, reference, 0.2, q),
            _sampling.evaluate_strain(field, reference, 0.4, q),
        )

    motion = _magnus.magnus_motion(
        0.07,
        _sampling.evaluate_strain_motion(field, reference, 0.2, q, qd),
        _sampling.evaluate_strain_motion(field, reference, 0.4, q, qd),
        qd,
    )
    assert_allclose(motion.twist, twist(q), atol=1e-14)
    assert_allclose(motion.jacobian, jax.jacfwd(twist)(q), atol=1e-14)
    assert_allclose(motion.twist_rate, jax.jvp(twist, (q,), (qd,))[1], atol=1e-14)
    expected = jax.jvp(lambda q: jax.jvp(twist, (q,), (qd,))[1], (q,), (qd,))[1]
    assert_allclose(motion.acceleration_bias, expected, atol=1e-14)
    assert float(jnp.linalg.norm(expected)) > 1e-5
    contracted = _magnus.magnus_kinematics(
        0.07,
        _sampling.strain_kinematics(field, reference, 0.2, q, qd),
        _sampling.strain_kinematics(field, reference, 0.4, q, qd),
    )
    for actual, expected in zip(contracted, motion, strict=True):
        assert_allclose(actual, expected, atol=1e-14)


def _pose_velocity(g, dg):
    omega = dg[:3, :3] @ g[:3, :3].T
    return jnp.concatenate(
        (jnp.array([omega[2, 1], omega[0, 2], omega[1, 0]]), dg[:3, 3])
    )


@pytest.mark.parametrize("floating", [False, True])
def test_mixed_chain_jacobians_rates_and_batches(floating):
    model = _field_robot(
        _field_segment(
            FixedBasisStrainParameterization(
                components=("sigma_x", "kappa_z"), order=0
            ),
            joint=JointSpec.revolute(axis="y"),
        ),
        _field_segment(
            SumStrainParameterization(
                SigmoidStrainParameterization(components=("kappa_y",)),
                GaussianPulseStrainParameterization(components=("kappa_z",)),
            ),
            length=0.2,
            points=6,
        ),
        floating_base=floating,
    )
    q = jnp.array([0.05, 0.01, 0.2, 0.3, 4.0, 0.4, -0.2, 3.0, 0.6])
    if floating:
        q = jnp.concatenate((jnp.array([0.1, -0.05, 0.02, 0.99, 0.03, -0.02, 0.01]), q))
    qd = jnp.linspace(-0.04, 0.05, model.num_velocities)
    s = jnp.array(0.43)
    qdot = model.configuration_derivative(q, qd)
    g, jacobian = model.forward_kinematics_and_jacobian_inertialframe(q, s)
    primal, dg = jax.jvp(lambda q: model.forward_kinematics(q, s), (q,), (qdot,))
    assert_allclose(primal, g, atol=1e-13)
    assert_allclose(jacobian @ qd, _pose_velocity(g, dg), rtol=2e-10, atol=2e-12)
    # Check every velocity column independently through the value-only traversal.
    directions = jax.jacfwd(lambda v: model.configuration_derivative(q, v))(
        jnp.zeros_like(qd)
    )
    dg_columns = jax.jacfwd(lambda q: model.forward_kinematics(q, s))(q) @ directions
    expected = jax.vmap(lambda dg: _pose_velocity(g, dg), in_axes=2, out_axes=1)(
        dg_columns
    )
    assert_allclose(jacobian, expected, atol=3e-12)
    j, rate = model.jacobian_and_time_derivative_inertialframe(q, qd, s)
    eps = 1e-5
    difference = (
        model.jacobian_inertialframe(q + eps * qdot, s)
        - model.jacobian_inertialframe(q - eps * qdot, s)
    ) / (2 * eps)
    assert_allclose(j, jacobian, atol=1e-13)
    assert_allclose(rate, difference, rtol=2e-7, atol=3e-10)
    assert_allclose(model.jacobian(q, s), jacobian, atol=1e-13)
    shared_j, shared_rate = model.jacobian_and_time_derivative(q, qd, s)
    assert_allclose(shared_j, jacobian, atol=1e-13)
    assert_allclose(shared_rate, rate, atol=1e-12)
    body, body_s = model.jacobian_and_arc_length_derivative_bodyframe(q, s)
    body_s_fd = (
        model.jacobian_bodyframe(q, s + eps) - model.jacobian_bodyframe(q, s - eps)
    ) / (2 * eps)
    assert body_s.shape == body.shape
    assert_allclose(body_s, body_s_fd, rtol=2e-6, atol=3e-9)
    points = jnp.array([0.43, 0.1, 0.3, 0.43, 0.5, 0.0])
    poses, jacobians = (
        model.forward_kinematics_and_jacobian_inertialframe_abscissa_batched(q, points)
    )
    assert_allclose(
        poses,
        jax.vmap(model.forward_kinematics, in_axes=(None, 0))(q, points),
        atol=1e-13,
    )
    assert_allclose(
        jacobians,
        jax.vmap(model.jacobian_inertialframe, in_axes=(None, 0))(q, points),
        atol=1e-13,
    )
    assert_allclose(
        model.strain_jacobian(q, s), jax.jacfwd(model.strain)(q, s), atol=1e-13
    )
    assert model.strain_jacobian(q, s).shape == (6, model.num_coordinates)
    # Reverse-mode is supported at arbitrary abscissae, without dynamic loops.
    for analytical in (False, True):
        with custom_jvp_mode(analytical):
            gradient = jax.jit(
                jax.grad(lambda q: jnp.sum(model.forward_kinematics(q, s)))
            )(q)
        expected_gradient = jnp.sum(
            jax.jacfwd(lambda q: model.forward_kinematics(q, s))(q), axis=(0, 1)
        )
        assert_allclose(gradient, expected_gradient, atol=1e-12)
    jax.clear_caches()


def test_independent_ode_reference_and_quadrature_convergence():
    q = jnp.array([1.3, 8.0, 0.4, -0.8, 5.0, 0.65])
    field = SumStrainParameterization(
        SigmoidStrainParameterization(components=("kappa_y",)),
        GaussianPulseStrainParameterization(components=("kappa_z",)),
    )
    length = 0.4

    def rhs(s, flat):
        x = s / length
        ky = float(q[0]) / (1 + onp.exp(float(q[1]) * (x - float(q[2]))))
        kz = float(q[3]) * onp.exp(-((float(q[4]) * (x - float(q[5]))) ** 2))
        hat = onp.array(
            [
                [0.0, -kz, ky, 1.0],
                [kz, 0.0, 0.0, 0.0],
                [-ky, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
            ]
        )
        return (flat.reshape(4, 4) @ hat).ravel()

    points = onp.array([0.13, 0.31, 0.4])
    reference = solve_ivp(
        rhs, (0.0, length), onp.eye(4).ravel(), t_eval=points, rtol=2e-12, atol=2e-14
    ).y.T.reshape(-1, 4, 4)
    errors = []
    for n in (5, 10, 20):
        model = _field_robot(_field_segment(field, length=length, points=n))
        actual = model.forward_kinematics_abscissa_batched(q, jnp.asarray(points))
        errors.append(float(jnp.max(jnp.abs(actual - reference))))
    assert errors[1] < errors[0] / 4
    assert errors[2] < errors[1] / 4
    assert errors[2] < 2e-6


class _CoupledStrain(StrainParameterization):
    gain: jax.Array

    @property
    def num_coordinates(self):
        return 2

    @property
    def coordinate_names(self):
        return ("bend", "coupling")

    def increment(self, s_normalized, q):
        # One coordinate affects multiple strain components; padding must never
        # enter this function, including in a heterogeneous robot.
        assert q.shape == (2,)
        return jnp.array(
            [
                0.0,
                self.gain * q[0] ** 2,
                q[0] * q[1] * s_normalized,
                0.02 * q[1] ** 2,
                0.0,
                0.0,
            ]
        )


def test_custom_numeric_parameters_and_length_update_are_differentiable():
    model = _field_robot(_field_segment(_CoupledStrain(jnp.array(1.3))), max_dof=5)
    q = jnp.array([0.3, 0.2])

    def updated(values):
        params = eqx.tree_at(
            lambda p: (
                p.segments[0].strain_parameterization.gain,
                p.segments[0].link.length,
            ),
            model.params,
            (values[0], values[1]),
        )
        return model.with_params(params)

    def objective(values):
        return jnp.sum(updated(values).forward_kinematics(q, 0.23))

    values = jnp.array([1.3, 0.3])
    gradient = jax.jit(jax.grad(objective))(values)
    eps = 1e-5
    finite = jnp.array(
        [
            (objective(values + eps * d) - objective(values - eps * d)) / (2 * eps)
            for d in jnp.eye(2)
        ]
    )
    assert_allclose(gradient, finite, rtol=2e-6, atol=2e-10)
    changed = updated(jnp.array([1.5, 0.35]))
    fresh = GVS(
        changed.params,
        changed.structure,
        backend="jax",
        base_pose=model.fixed_base_pose,
    )
    assert_allclose(
        changed.forward_kinematics(q, 0.23),
        fresh.forward_kinematics(q, 0.23),
        atol=1e-13,
    )
    assert_allclose(
        model.strain_jacobian(q, 0.1), jax.jacfwd(model.strain)(q, 0.1), atol=1e-13
    )
    points = jnp.array([0.07, 0.21])
    padded_q_link = model._min_size_gathered(q)[0, 1]
    values, derivatives = model._threadlike_strain_and_derivative(
        padded_q_link, jnp.array(0), points
    )
    expected = jax.vmap(
        lambda s: jax.jvp(lambda x: model.strain(q, x), (s,), (jnp.ones_like(s),))
    )(points)
    assert_allclose(values, expected[0], atol=1e-13)
    assert_allclose(derivatives, expected[1], atol=1e-13)


def test_boundaries_scaling_and_unimplemented_operations():
    model = _field_robot(
        _field_segment(SigmoidStrainParameterization(components=("kappa_y",))),
        _field_segment(
            GaussianPulseStrainParameterization(components=("sigma_x",)),
            joint=JointSpec.revolute(axis="z"),
        ),
        scale_rotational_basis_by_length=True,
    )
    q = jnp.array([0.2, 4.0, 0.4, 0.1, 0.1, 3.0, 0.5])
    left = model.strain(q, 0.3)
    right = model.strain(q, 0.3, segment_index=1)
    assert left[1] != 0 and left[3] == 1.0
    assert right[1] == 0 and right[3] > 1.0
    field = model.params.segments[0].strain_parameterization
    assert_allclose(model.strain(q, 0.12)[1], field.increment(0.4, q[:3])[1] / 0.3)
    assert_allclose(
        model.strain_jacobian(q, 0.12), jax.jacfwd(model.strain)(q, 0.12), atol=1e-13
    )
    value, derivative = jax.jvp(
        lambda s: model.forward_kinematics(q, s), (jnp.array(0.12),), (jnp.array(1.0),)
    )
    h = 1e-6
    assert_allclose(
        derivative,
        (model.forward_kinematics(q, 0.12 + h) - model.forward_kinematics(q, 0.12 - h))
        / (2 * h),
        atol=1e-9,
    )
    assert_allclose(
        model.forward_kinematics_tips(q)[0],
        model.forward_kinematics(q, 0.3),
        atol=1e-13,
    )
    with pytest.raises(NotImplementedError, match="elastic_force_derivative_q"):
        model.stiffness_matrix()
    with pytest.raises(NotImplementedError, match="FixedBasisStrainParameterization"):
        material_operators_from_params(model.params, model.structure)
    GVS(model.params, model.structure, backend="warp")
    for operands in (GVSOperands, GVSKinematicsOperands):
        assert (
            operands.from_model(model, block_dim=1).strain_parameterization is not None
        )


def test_existing_linear_path_does_not_enter_general_traversal(monkeypatch):
    model = _field_robot(
        _field_segment(
            FixedBasisStrainParameterization(components=("kappa_y", "kappa_z"), order=1)
        )
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("Linear evaluation entered the general traversal")

    monkeypatch.setattr(_kinematics, "pose", forbidden)
    monkeypatch.setattr(_kinematics, "sample", forbidden)
    q = jnp.linspace(-0.03, 0.02, model.num_coordinates)
    model.forward_kinematics(q, 0.23).block_until_ready()
    monkeypatch.setattr(_sampling, "strain_kinematics", forbidden)
    monkeypatch.setattr(GVS, "_eval_B_segment", forbidden)
    monkeypatch.setattr(GVS, "_magnus_jacobian_time_derivative_step_terms", forbidden)
    model.forward_dynamics(0.0, model.pack_state(q, q)).block_until_ready()


@pytest.mark.parametrize("floating", [False, True])
def test_fixed_basis_pose_queries_match_general_integration(floating):
    """Cached pose traversal agrees at partial cells and heterogeneous boundaries."""
    model = _field_robot(
        _field_segment(
            FixedBasisStrainParameterization(
                family="legendre", components=("sigma_x", "kappa_z"), order=(0, 2)
            ),
            points=5,
            joint=JointSpec.revolute(axis="y"),
        ),
        _field_segment(
            FixedBasisStrainParameterization(components=("kappa_y",), order=1),
            length=0.2,
            points=6,
        ),
        floating_base=floating,
        scale_rotational_basis_by_length=True,
    )
    q = jnp.linspace(-0.04, 0.07, model.num_internal_dofs)
    if floating:
        q = jnp.concatenate((jnp.array([0.1, -0.05, 0.02, 0.99, 0.03, -0.02, 0.01]), q))
    points = jnp.array([0.0, 0.13, 0.3, 0.37, 0.5])
    # Runtime lookup must retain its side convention at cell boundaries and
    # agree on either side, including segments with different padding widths.
    knots = jnp.concatenate(
        [
            model.segment_end_positions[i]
            + model.segment_lengths[i]
            * model.integration_points[i, 1 : segment.num_gauss_points + 1]
            for i, segment in enumerate(model.structure.segments)
        ]
    )
    points = jnp.concatenate((points, knots, knots - 1e-8, knots + 1e-8))
    direction = jnp.linspace(-0.02, 0.03, q.size)

    def evaluate(pose):
        def point(s):
            value, tangent = jax.jvp(pose, (q, s), (direction, jnp.ones_like(s)))
            return pose(q, s), value, tangent

        return jax.jit(jax.vmap(point))(points)

    actual = evaluate(lambda q, s: model.forward_kinematics(q, s))
    expected = evaluate(lambda q, s: _kinematics.pose(model, q, s))
    for a, b in zip(actual, expected, strict=True):
        assert_allclose(a, b, atol=2e-11, rtol=2e-9)
    jax.clear_caches()


@pytest.mark.parametrize(
    "family,num_segments",
    [
        (family, 1)
        for family in (
            "monomial",
            "legendre",
            "chebyshev",
            "fourier",
            "gaussian",
            "imq",
        )
    ]
    + [("legendre", 3)],
)
def test_fixed_basis_tip_pose_derivatives(family, num_segments):
    """Cached values retain first, second, and mixed endpoint derivatives."""
    model = _field_robot(
        *(
            _field_segment(
                FixedBasisStrainParameterization(
                    family=family,
                    components=("kappa_z", "kappa_y"),
                    order=2 if family == "legendre" else 1,
                )
            )
            for _ in range(num_segments)
        ),
        scale_rotational_basis_by_length=True,
    )
    q = jnp.linspace(-0.08, 0.12, model.num_coordinates)
    dq = jnp.linspace(0.03, -0.02, q.size)
    s = model.length
    cotangent = jnp.arange(16, dtype=q.dtype).reshape(4, 4) / 16

    def products(pose, *, reference=False):
        # Forward AD is also available for legacy polynomial value evaluators
        # whose dynamically bounded loops cannot be transposed in reverse mode.
        derivative = jax.jacfwd if reference else jax.grad

        def loss(q, s):
            return jnp.sum(cotangent * pose(q, s))

        def evaluate(q, s):
            value, direction = jax.jvp(pose, (q, s), (dq, jnp.array(0.37)))
            gradient = derivative(loss, argnums=(0, 1))(q, s)
            mixed = jax.jvp(
                lambda s: derivative(loss)(q, s), (s,), (jnp.ones_like(s),)
            )[1]
            second = derivative(derivative(loss, argnums=1), argnums=1)(q, s)
            return pose(q, s), value, direction, gradient, mixed, second

        return jax.jit(evaluate)

    for analytical in (False, True):
        with custom_jvp_mode(analytical):
            actual_fn = products(lambda q, s: model.forward_kinematics(q, s))
            expected_fn = products(
                lambda q, s: _kinematics.pose(model, q, s), reference=True
            )
            # Both queries compile with a runtime abscissa. Exercise cached and
            # resampled branches of that same executable, including derivatives.
            for abscissa in (s, 0.37 * s, 0.73 * s):
                actual = actual_fn(q, abscissa)
                expected = expected_fn(q, abscissa)
                for a, b in zip(
                    jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True
                ):
                    assert_allclose(a, b, atol=2e-10, rtol=2e-8)
    # The endpoint derivative is the limit from inside the backbone, not zero
    # or the half derivative produced by a symmetric clipping convention.
    slope = jax.jit(jax.jacfwd(model.forward_kinematics, argnums=1))(q, s)
    assert jnp.linalg.norm(slope) > 0.1
    for h in (1e-4, 5e-5):
        difference = (
            3 * model.forward_kinematics(q, s)
            - 4 * model.forward_kinematics(q, s - h)
            + model.forward_kinematics(q, s - 2 * h)
        ) / (2 * h)
        assert_allclose(slope, difference, atol=3e-6, rtol=3e-5)
    jax.clear_caches()


@pytest.mark.parametrize("num_segments", [1, 3])
def test_fixed_basis_tip_reuses_cached_samples(monkeypatch, num_segments):
    model = _field_robot(
        *[
            _field_segment(
                FixedBasisStrainParameterization(components=("kappa_y",), order=2),
                length=length,
                points=5 + i,
            )
            for i, length in enumerate((0.1, 0.2, 0.3)[:num_segments])
        ]
    )
    q = jnp.linspace(-0.02, 0.04, model.num_coordinates)
    calls = []
    partial_calls = []
    original = GVS._eval_B_segment
    original_partial = _kinematics._fixed_basis_partial_link_pose

    def sampled(self, index, points):
        jax.debug.callback(lambda: calls.append(index), ordered=True)
        return original(self, index, points)

    def partial(*args):
        jax.debug.callback(lambda: partial_calls.append(True), ordered=True)
        return original_partial(*args)

    monkeypatch.setattr(GVS, "_eval_B_segment", sampled)
    monkeypatch.setattr(_kinematics, "_fixed_basis_partial_link_pose", partial)
    query = jax.jit(lambda q, s: model.forward_kinematics(q, s))
    for tip in (model.length, *model.segment_end_positions[1:]):
        query(q, tip).block_until_ready()
    jax.effects_barrier()
    assert not calls
    # All devices and segment counts reuse the prepared endpoint transforms.
    assert not partial_calls
    partial_calls.clear()
    # A nearby interior query must still resample; this is an exact-tip check.
    query(q, model.length - 1e-5).block_until_ready()
    jax.effects_barrier()
    assert len(calls) == 1
    assert len(partial_calls) == 1
    jax.clear_caches()


def test_fixed_basis_tip_length_update_derivative():
    model = _field_robot(
        _field_segment(
            FixedBasisStrainParameterization(components=("kappa_y",), order=2)
        ),
        _field_segment(
            FixedBasisStrainParameterization(components=("kappa_z",), order=1),
            length=0.2,
            points=7,
        ),
        scale_rotational_basis_by_length=True,
    )
    q = jnp.linspace(-0.04, 0.07, model.num_coordinates)

    def poses(lengths):
        params = eqx.tree_at(
            lambda p: tuple(seg.link.length for seg in p.segments),
            model.params,
            tuple(lengths),
        )
        current = model.with_params(params)
        return (
            current.forward_kinematics(q, current.length),
            current._forward_kinematics_gauss(current._min_size_gathered(q))[-1, -1],
        )

    fn = jax.jit(lambda lengths: jax.jvp(poses, (lengths,), (jnp.array([0.2, -0.1]),)))
    for lengths in (jnp.array([0.3, 0.2]), jnp.array([0.23, 0.37])):
        values, directions = fn(lengths)
        assert_allclose(values[0], values[1], atol=2e-12)
        assert_allclose(directions[0], directions[1], atol=2e-11, rtol=2e-9)
    jax.clear_caches()


def test_lower_precision_coordinates_promote_with_model_arrays():
    model = _field_robot(
        _field_segment(SigmoidStrainParameterization(components=("kappa_y",)))
    )
    q = jnp.array([0.3, 4.0, 0.4], dtype=jnp.float32)
    pose, jacobian = model.forward_kinematics_and_jacobian_inertialframe(q, 0.19)
    expected = model.forward_kinematics_and_jacobian_inertialframe(
        q.astype(jnp.float64), 0.19
    )
    assert_allclose(pose, expected[0], atol=1e-13)
    assert_allclose(jacobian, expected[1], atol=1e-13)
    relative = model.relative_segment_kinematics(q)
    assert_allclose(
        relative[0][0], model.forward_kinematics(q, model.length), atol=1e-13
    )


class _GeneralLinearStrain(StrainParameterization):
    """Force the general traversal for comparison with cached linear kernels."""

    linear: FixedBasisStrainParameterization

    @property
    def num_coordinates(self):
        return self.linear.num_coordinates

    @property
    def coordinate_names(self):
        return self.linear.coordinate_names

    def increment(self, s_normalized, q):
        return self.linear.increment(s_normalized, q)


@pytest.mark.parametrize("scaled", [False, True])
def test_general_traversal_matches_linear_kernels(scaled):
    field = FixedBasisStrainParameterization(
        components=("sigma_x", "kappa_z", "kappa_y"), order=(0, 1, 0)
    )
    kwargs = {"scale_rotational_basis_by_length": scaled}
    linear = _field_robot(_field_segment(field, points=5), **kwargs)
    general = _field_robot(
        _field_segment(_GeneralLinearStrain(field), points=5), **kwargs
    )
    q = jnp.array([0.03, 0.2, -0.1, 0.05])
    qd = jnp.array([-0.02, 0.04, 0.03, 0.01])
    # The batched general motion preparation must agree with the independent
    # cached fixed-basis kernels, including inverse adjoints and acceleration bias.
    from soromox.systems.gvs import _dynamics

    expected = _dynamics._prepare(linear, q, qd)
    actual = _dynamics._prepare(general, q, qd)
    # Each execution path uses its own coordinate column order; compare the
    # resulting public dynamics terms below rather than local padded columns.
    for a, b in zip(
        actual[0][:1] + actual[0][2:4], expected[0][:1] + expected[0][2:4], strict=True
    ):
        assert_allclose(a, b, atol=2e-11, rtol=2e-9)
    for a, b in zip(
        general.dynamics_terms(q, qd), linear.dynamics_terms(q, qd), strict=True
    ):
        assert_allclose(a, b, atol=2e-11, rtol=2e-9)
    for method, args in (
        ("forward_kinematics", (q, 0.19)),
        ("jacobian_inertialframe", (q, 0.19)),
        ("jacobian_and_arc_length_derivative_bodyframe", (q, jnp.array(0.19))),
        ("jacobian_and_time_derivative_inertialframe", (q, qd, 0.19)),
        ("relative_segment_kinematics", (q,)),
        ("integration_kinematics", (q, qd)),
    ):
        expected = getattr(linear, method)(*args)
        actual = getattr(general, method)(*args)
        for a, b in zip(
            jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True
        ):
            assert_allclose(a, b, atol=2e-11, rtol=2e-9, err_msg=method)
    # Both quadrature helper contracts must preserve endpoint weights and the
    # optional contraction of the Jacobian rate.
    for include_tip in (False, True):
        expected = linear._integration_kinematics(
            q, qd, convective_only_jd=True, include_tip=include_tip
        )
        actual = general._integration_kinematics(
            q, qd, convective_only_jd=True, include_tip=include_tip
        )
        for a, b in zip(actual, expected, strict=True):
            assert_allclose(a, b, atol=2e-11, rtol=2e-9)
    jax.clear_caches()


class _ReparameterizedLinear(StrainParameterization):
    linear: FixedBasisStrainParameterization
    alpha: jax.Array

    @property
    def num_coordinates(self):
        return self.linear.num_coordinates

    @property
    def coordinate_names(self):
        return self.linear.coordinate_names

    def increment(self, s_normalized, q):
        return self.linear.increment(s_normalized, q + self.alpha * q**3)


def _mechanics_model(
    *,
    nonlinear=True,
    floating=False,
    full=False,
    scaled=False,
    material=None,
    actuators=(),
    passive_elements=(),
):
    linear = FixedBasisStrainParameterization(
        components=("sigma_x", "kappa_z", "kappa_y"), order=0
    )
    field = _ReparameterizedLinear(linear, jnp.array(0.4)) if nonlinear else linear
    if material is None:
        material = IsotropicMaterial(
            young_modulus=2000.0, poisson_ratio=0.3, material_damping_coefficient=0.02
        )
    model = GVS.from_segments(
        [
            GVSSegment(
                joint=JointSpec.fixed(),
                link=LinkSpec.circular(
                    length=0.3,
                    radius=LinearProfile(0.02, 0.017),
                    density=1000.0,
                    reference_strain=[0.03, -0.02, 0.04, 1.0, 0.01, 0.0],
                    material=material,
                ),
                strain_parameterization=field,
                num_gauss_points=5,
            )
        ],
        backend="jax",
        floating_base=floating,
        base_pose=None if floating else jnp.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
        scale_rotational_basis_by_length=scaled,
        actuators=actuators,
        passive_elements=passive_elements,
    )
    if full:
        inertia = spatial_inertia(
            0.04,
            jnp.array([0.01, -0.015, 0.02]),
            jnp.diag(jnp.array([0.001, 0.002, 0.003])),
        )
        link = model.params.segments[0].link.replace(tip_inertia=inertia)
        params = model.params.replace(
            segments=(model.params.segments[0].replace(link=link),)
        )
        model = GVS(
            params,
            model.structure,
            backend="jax",
            floating_base=floating,
            base_pose=None if floating else model.fixed_base_pose,
        )
    return model


def _mechanics_state(model):
    q = jnp.array([0.04, 0.25, -0.18])
    if model.floating_base:
        q = jnp.concatenate((jnp.array([0.1, -0.03, 0.04, 0.99, 0.02, -0.03, 0.01]), q))
    return q, jnp.linspace(-0.04, 0.05, model.num_velocities)


@pytest.mark.parametrize(
    "floating,full,scaled",
    [(False, False, False), (False, True, True), (True, True, False)],
)
def test_transformed_dynamics_energy_and_power(floating, full, scaled):
    model = _mechanics_model(floating=floating, full=full, scaled=scaled)
    reference = _mechanics_model(
        nonlinear=False, floating=floating, full=full, scaled=scaled
    )
    q, qd = _mechanics_state(model)
    nbq, nbv = model.num_base_coordinates, model.num_base_velocities
    internal = q[nbq:]
    r = q.at[nbq:].set(internal + 0.4 * internal**3)
    diagonal = jnp.concatenate((jnp.ones(nbv), 1 + 1.2 * internal**2))
    transform = jnp.diag(diagonal)
    rd = transform @ qd
    bias = jnp.concatenate((jnp.zeros(nbv), 2.4 * internal * qd[nbv:] ** 2))
    mr, cr, gr = reference.dynamics_terms(r, rd)
    m, c, g = model.dynamics_terms(q, qd)
    assert_allclose(m, transform.T @ mr @ transform, rtol=2e-10, atol=1e-12)
    assert_allclose(c, transform.T @ (cr + mr @ bias), rtol=3e-9, atol=1e-12)
    assert_allclose(g, transform.T @ gr, rtol=2e-10, atol=1e-12)
    assert_allclose(
        model.elastic_force(q),
        transform.T @ reference.elastic_force(r),
        rtol=1e-11,
        atol=1e-13,
    )
    assert_allclose(
        model.damping_matrix(q),
        transform.T @ reference.damping_matrix(r) @ transform,
        rtol=1e-11,
        atol=1e-13,
    )
    assert_allclose(
        model._passive_force(q, qd),
        transform.T @ reference._passive_force(r, rd),
        rtol=1e-11,
        atol=1e-13,
    )
    assert_allclose(model.elastic_energy(q), reference.elastic_energy(r), rtol=1e-11)
    assert_allclose(
        model.gravitational_energy(q),
        reference.gravitational_energy(r),
        rtol=1e-10,
        atol=1e-12,
    )
    qdot = model.configuration_derivative(q, qd)
    assert_allclose(
        jax.jvp(model.gravitational_energy, (q,), (qdot,))[1], g @ qd, atol=2e-10
    )
    assert_allclose(
        jax.jvp(model.elastic_energy, (q,), (qdot,))[1],
        model.elastic_force(q) @ qd,
        atol=1e-12,
    )
    md = jax.jvp(model.inertia_matrix, (q,), (qdot,))[1]
    assert_allclose(qd @ md @ qd / 2, qd @ c, atol=2e-11)
    qdd = jnp.linspace(-0.1, 0.1, model.num_velocities)
    required = model.inverse_dynamics(q, qd, qdd)
    assert_allclose(required, m @ qdd + c + g + model.passive_force(q, qd), atol=1e-11)
    result = model.forward_dynamics(0.0, model.pack_state(q, qd), (None, required))
    assert_allclose(result[: model.num_coordinates], qdot, atol=1e-12)
    assert_allclose(result[model.num_coordinates :], qdd, rtol=1e-6, atol=2e-7)
    assert_allclose(model.coriolis_matrix(q, qd) @ qd, c, atol=1e-11)
    assert onp.min(onp.linalg.eigvalsh(onp.asarray(m))) > 0
    jax.clear_caches()


def test_sectional_material_and_parameter_updates():
    a = jnp.eye(6).at[1, 3].set(0.2)
    material = SectionalLinearMaterial(elastic=a.T @ a, viscous=0.02 * jnp.eye(6))
    model = _mechanics_model(material=material)
    q, qd = _mechanics_state(model)
    assert_allclose(
        model.elastic_force(q), jax.grad(model.elastic_energy)(q), atol=1e-12
    )
    assert_allclose(
        model.elastic_force_derivative_q(q),
        jax.hessian(model.elastic_energy)(q),
        atol=1e-11,
    )
    assert qd @ model.damping_matrix(q) @ qd >= 0

    def updated(x):
        params = eqx.tree_at(
            lambda p: (p.segments[0].link.material.elastic, p.segments[0].link.length),
            model.params,
            (x[0] * material.elastic, x[1]),
        )
        return model.with_params(params)

    def loss(x):
        return updated(x).elastic_energy(q)

    x = jnp.array([1.2, 0.32])
    eps = 1e-5
    gradient = jax.jit(jax.grad(loss))(x)
    fd = jnp.array(
        [(loss(x + eps * d) - loss(x - eps * d)) / (2 * eps) for d in jnp.eye(2)]
    )
    assert_allclose(gradient, fd, rtol=1e-9, atol=1e-11)

    # Compare the combined stress projection with separate public operators,
    # including derivatives of physical material and length parameters.
    def passive(x, q, qd):
        return updated(x)._passive_force(q, qd)

    def separate(x, q, qd):
        robot = updated(x)
        return robot._elastic_force(q) + robot.damping_matrix(q) @ qd

    for function in (passive, separate):
        value = jax.jit(function)(x, q, qd)
        derivatives = jax.jit(jax.jacfwd(function, argnums=(0, 1, 2)))(x, q, qd)
        if function is passive:
            actual = value, derivatives
        else:
            for a, b in zip(
                jax.tree.leaves(actual),
                jax.tree.leaves((value, derivatives)),
                strict=True,
            ):
                assert_allclose(a, b, rtol=1e-9, atol=1e-11)
    changed = updated(x)
    fresh = GVS(
        changed.params,
        changed.structure,
        backend="jax",
        base_pose=model.fixed_base_pose,
    )
    assert_allclose(changed.elastic_force(q), fresh.elastic_force(q), atol=1e-12)
    iso = model.with_isotropic_material(
        IsotropicMaterialParams(
            young_modulus=3000.0, poisson_ratio=0.3, material_damping_coefficient=0.02
        )
    )
    assert isinstance(iso.params.segments[0].link.material, IsotropicMaterial)
    assert iso.params.segments[0].link.stiffness is None
    assert_allclose(iso.elastic_force(q), jax.grad(iso.elastic_energy)(q), atol=1e-12)
    jax.clear_caches()


def test_tendon_projection_passive_forces_and_friction():
    routing = ThreadlikeRouting.linear(
        intercept=jnp.array([[0.0, 0.01, 0.0], [0.0, -0.01, 0.005]]),
        slope=jnp.array([[0.0, 0.003, 0.0], [0.0, 0.0, 0.002]]),
        start_segment_index=(0, 0),
        end_segment_index=(0, 0),
    )
    passive = ThreadlikeImpedance(
        routing=routing,
        stiffness=jnp.array([10.0, 15.0]),
        damping=jnp.array([0.2, 0.3]),
        rest_length=jnp.array([0.29, 0.30]),
    )
    coordinate = CoordinateImpedance(
        coordinate_indices=(0, 2),
        stiffness=jnp.array([[0.4, 0.1], [0.1, 0.5]]),
        damping=0.03 * jnp.eye(2),
        rest_configuration=jnp.array([0.02, -0.1]),
    )
    model = _mechanics_model(
        actuators=ThreadlikeActuator.tendons(routing),
        passive_elements=(passive, coordinate),
    )
    q, qd = _mechanics_state(model)
    u = jnp.array([0.2, 0.3])
    jl = jax.jacfwd(lambda q: model._threadlike_path_lengths(q, routing))(q)
    assert_allclose(model._threadlike_path_length_jacobian(q, routing), jl, atol=1e-12)
    assert_allclose(model.actuation_matrix(q), -jl.T, atol=1e-12)
    assert_allclose(model.actuation_force(q, u), -jl.T @ u, atol=1e-12)
    assert_allclose(qd @ model.actuation_force(q, u), (-jl @ qd) @ u, atol=1e-12)
    assert_allclose(
        model.elastic_force(q), jax.grad(model.elastic_energy)(q), atol=1e-12
    )
    for analytical in (False, True):
        with custom_jvp_mode(analytical):
            jq, jv = model.passive_force_jacobians(q, qd)
        expected = jax.jacfwd(
            lambda q, v: model._elastic_force(q) + model.damping_matrix(q) @ v,
            argnums=(0, 1),
        )(q, qd)
        assert_allclose(jq, expected[0], atol=1e-10)
        assert_allclose(jv, expected[1], atol=1e-12)
    friction = ThreadlikeFriction.capstan(coefficient=0.1)
    lossy = model._threadlike_actuation_matrix(q, routing, friction)
    assert jnp.all(jnp.isfinite(lossy))
    assert (
        float(jnp.linalg.norm(lossy - model._threadlike_actuation_matrix(q, routing)))
        > 1e-8
    )
    jax.clear_caches()


def test_canonical_linear_material_refresh_and_state_parameter_gradients():
    model = _mechanics_model(nonlinear=False)
    q, qd = _mechanics_state(model)
    stiffness = model.stiffness_matrix()

    link = model.params.segments[0].link
    updated = model.with_params(
        model.params.replace(
            segments=(
                model.params.segments[0].replace(
                    link=link.replace(
                        length=1.3 * link.length,
                        material=link.material.replace(
                            young_modulus=2 * link.material.young_modulus
                        ),
                    )
                ),
            )
        )
    )
    assert_allclose(updated.stiffness_matrix(), 2.6 * stiffness, rtol=1e-12)
    nonlinear = _mechanics_model()
    y = nonlinear.pack_state(q, qd)
    direction = jnp.linspace(-0.02, 0.03, y.size)

    def flow(y):
        return nonlinear.forward_dynamics(0.0, y)

    with custom_jvp_mode(False):
        tangent = jax.jit(lambda y: jax.jvp(flow, (y,), (direction,))[1])(y)
        cotangent = jax.jit(lambda y: jax.vjp(flow, y)[1](direction)[0])(y)
    assert_allclose(tangent @ direction, cotangent @ direction, rtol=2e-9, atol=1e-9)
    eps = 1e-5
    assert_allclose(
        tangent,
        (flow(y + eps * direction) - flow(y - eps * direction)) / (2 * eps),
        rtol=3e-6,
        atol=2e-6,
    )

    def loss(young):
        params = eqx.tree_at(
            lambda p: p.segments[0].link.material.young_modulus, nonlinear.params, young
        )
        robot = nonlinear.with_params(params)
        # A short rollout verifies state and material differentiation together.
        state_ = y
        for _ in range(2):
            state_ = state_ + 1e-5 * robot.forward_dynamics(0.0, state_)
        return jnp.sum(state_**2)

    young = nonlinear.params.segments[0].link.material.young_modulus
    derivative = jax.jit(jax.grad(loss))(young)
    assert_allclose(
        derivative, (loss(young + 0.1) - loss(young - 0.1)) / 0.2, rtol=2e-5, atol=1e-12
    )
    jax.clear_caches()


@pytest.mark.parametrize("kind", ["sigmoid", "gaussian"])
def test_nonlinear_shapes_and_mixed_chain_quadrature(kind):
    from soromox.systems import (
        GaussianPulseStrainParameterization,
        SigmoidStrainParameterization,
    )
    from soromox.utils.lie_algebra import se3

    field = (
        SigmoidStrainParameterization
        if kind == "sigmoid"
        else GaussianPulseStrainParameterization
    )(components=("kappa_y",))

    def link(length):
        return LinkSpec.circular(
            length=length,
            radius=0.02,
            density=1000.0,
            reference_strain=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            young_modulus=2000.0,
            shear_modulus=1000.0,
            material_damping_coefficient=0.01,
        )

    model = GVS.from_segments(
        [
            GVSSegment(
                joint=JointSpec.fixed(),
                link=link(0.2),
                strain_parameterization=FixedBasisStrainParameterization(
                    components=("sigma_x", "kappa_z")
                ),
                num_gauss_points=5,
            ),
            GVSSegment(
                joint=JointSpec.prismatic(axis="z"),
                link=link(0.3),
                strain_parameterization=field,
                num_gauss_points=6,
            ),
        ],
        backend="jax",
    )
    q = jnp.array([0.02, 0.1, 0.01, 0.8, 3.5, 0.4])
    qd = jnp.linspace(-0.03, 0.04, 6)
    mass, bias, gravity = model.dynamics_terms(q, qd)
    _, jacobian, rate = model.integration_kinematics(q, qd)
    diagonal = model.weighted_inertias
    expected = jnp.einsum("spai,spa,spaj->ij", jacobian, diagonal, jacobian)
    assert_allclose(mass, expected, rtol=1e-10, atol=1e-12)
    velocity = jacobian @ qd
    force = diagonal * (rate @ qd) + jax.vmap(jax.vmap(se3.coadjoint_action))(
        velocity, diagonal * velocity
    )
    assert_allclose(
        bias, jnp.einsum("spai,spa->i", jacobian, force), rtol=1e-9, atol=1e-12
    )
    assert_allclose(
        gravity, jax.grad(model.gravitational_energy)(q), rtol=1e-10, atol=1e-11
    )
    assert_allclose(
        model.elastic_force(q),
        jax.grad(model.elastic_energy)(q),
        rtol=1e-10,
        atol=1e-12,
    )
    assert_allclose(
        model.elastic_force_derivative_q(q),
        jax.hessian(model.elastic_energy)(q),
        rtol=1e-9,
        atol=1e-12,
    )
    batched = model.dynamics_terms(jnp.stack((q, q)), jnp.stack((qd, qd)))
    assert_allclose(batched[0][0], mass, atol=1e-12)
    jax.clear_caches()


def test_straight_span_routing_and_static_equilibrium():
    from scipy.optimize import root

    from soromox.actuation import RoutingSpanParams, StraightSpanRouting

    routing = StraightSpanRouting(
        RoutingSpanParams(
            jnp.array([[0.0, 0.01, 0.0]]),
            jnp.array([[0.0, -0.01, 0.005]]),
            (0,),
            (0,),
            (0,),
        )
    )
    impedance = CoordinateImpedance(
        coordinate_indices=(0, 1, 2),
        stiffness=10 * jnp.eye(3),
        damping=0.1 * jnp.eye(3),
        rest_configuration=jnp.array([0.01, 0.0, 0.0]),
    )
    model = _mechanics_model(
        actuators=ThreadlikeActuator.tendons(routing), passive_elements=(impedance,)
    )
    q, qd = _mechanics_state(model)

    def lengths(q):
        return routing.solve_routing(model, q, backend="jax").path_lengths

    expected = jax.jacfwd(lengths)(q)
    assert_allclose(model.actuation_matrix(q), -expected.T, rtol=1e-10, atol=1e-12)
    with custom_jvp_mode(True):
        derivatives = model.actuation_force_jacobians(q, qd, jnp.array([0.2]))
    assert_allclose(
        derivatives[0],
        jax.jacfwd(lambda q: model.actuation_force(q, jnp.array([0.2])))(q),
        rtol=1e-9,
        atol=1e-12,
    )
    # An independent root solver consumes the public nonlinear static balance.
    applied = model.potential_force(q)
    residual = jax.jit(lambda x: model.potential_force(x) - applied)
    tangent = jax.jit(jax.jacfwd(residual))
    equilibrium = root(
        lambda x: onp.asarray(residual(jnp.asarray(x))),
        onp.asarray(q) + 0.01,
        jac=lambda x: onp.asarray(tangent(jnp.asarray(x))),
        tol=1e-10,
    )
    assert equilibrium.success
    assert_allclose(equilibrium.x, q, rtol=1e-8, atol=1e-10)
    jax.clear_caches()


def test_native_warp_rejects_custom_fields_without_an_adapter():
    model = _mechanics_model()
    for operands in (GVSOperands, GVSKinematicsOperands):
        with pytest.raises(NotImplementedError, match="no strain adapter"):
            operands.from_model(model, block_dim=1)
    with pytest.raises(NotImplementedError, match="native Warp adapter"):
        GVS(model.params, model.structure, backend="warp")


def test_material_validation_and_construction_inputs():
    from dataclasses import replace

    material = IsotropicMaterial(young_modulus=2000.0, poisson_ratio=0.3)
    spec = LinkSpec.circular(
        length=0.3,
        radius=0.02,
        density=1000.0,
        reference_strain=[0, 0, 0, 1, 0, 0],
        material=material,
    )
    assert replace(spec, length=0.4).material is material
    with pytest.raises(ValueError, match="material or direct"):
        LinkSpec.circular(
            length=0.3,
            radius=0.02,
            density=1000.0,
            reference_strain=[0, 0, 0, 1, 0, 0],
            material=material,
            young_modulus=2000.0,
        )
    with pytest.raises(ValueError, match="positive semidefinite"):
        SectionalLinearMaterial(elastic=-jnp.eye(6), viscous=jnp.eye(6))
    with pytest.raises(ValueError, match="scalar"):
        IsotropicMaterial(young_modulus=jnp.ones(2), poisson_ratio=0.3)
    model = _mechanics_model()
    with pytest.raises(ValueError, match=r"Update link.material"):
        model.params.segments[0].link.replace(stiffness=jnp.eye(3), damping=jnp.eye(3))
    segment = model.params.segments[0]
    matrices_only = segment.link.replace(
        material=None, stiffness=jnp.eye(3), damping=jnp.eye(3)
    )
    with pytest.raises(ValueError, match="requires link.material"):
        model.with_params(
            model.params.replace(segments=(segment.replace(link=matrices_only),))
        )
    with pytest.raises(ValueError, match="coordinate_indices"):
        _mechanics_model(
            passive_elements=(
                CoordinateImpedance(
                    coordinate_indices=(5,),
                    stiffness=jnp.eye(1),
                    damping=jnp.eye(1),
                    rest_configuration=jnp.zeros(1),
                ),
            )
        )


@pytest.mark.parametrize("update_api", ["canonical", "bulk"])
def test_fixed_basis_matrix_updates_and_optional_coordinate_impedance(update_api):
    stiffness = jnp.array([[2.0, 0.3], [0.3, 1.0]])
    damping = jnp.array([[0.2, 0.04], [0.04, 0.1]])
    model = GVS.from_segments(
        [
            GVSSegment(
                joint=JointSpec.fixed(),
                link=LinkSpec.circular(
                    length=0.3,
                    radius=0.02,
                    density=1000.0,
                    reference_strain=[0, 0, 0, 1, 0, 0],
                    stiffness=stiffness,
                    damping=damping,
                ),
                strain_parameterization=FixedBasisStrainParameterization(
                    components=("kappa_z", "kappa_y"), order=0
                ),
                num_gauss_points=5,
            )
        ],
        backend="jax",
    )
    if update_api == "canonical":
        params = eqx.tree_at(
            lambda p: (p.segments[0].link.stiffness, p.segments[0].link.damping),
            model.params,
            (1.7 * stiffness, 1.4 * damping),
        )
        updated = model.with_params(params)
    else:
        updated = model.update_link_params(
            stiffness=(1.7 * stiffness,),
            damping=(1.4 * damping,),
        )
    q, qd = jnp.array([0.2, -0.3]), jnp.array([-0.1, 0.4])
    assert updated.params.segments[0].link.material is None
    assert_allclose(model.elastic_force(q), stiffness @ q, atol=1e-12)
    assert_allclose(updated.stiffness_matrix(), 1.7 * stiffness, atol=1e-12)
    assert_allclose(updated.elastic_energy(q), 0.5 * q @ (1.7 * stiffness) @ q)
    assert_allclose(
        updated.passive_force(q, qd), 1.7 * stiffness @ q + 1.4 * damping @ qd
    )
    with custom_jvp_mode(True):
        jq, jv = updated.passive_force_jacobians(q, qd)
    assert_allclose(jq, 1.7 * stiffness, atol=1e-12)
    assert_allclose(jv, 1.4 * damping, atol=1e-12)

    # Only the increment is attached: adding the full matrices would double-count.
    impedance = CoordinateImpedance(
        coordinate_indices=(0, 1),
        stiffness=0.7 * stiffness,
        damping=0.4 * damping,
        rest_configuration=jnp.zeros(2),
    )
    augmented = GVS(
        model.params, model.structure, backend="jax", passive_elements=(impedance,)
    )
    assert_allclose(augmented.elastic_energy(q), updated.elastic_energy(q))
    assert_allclose(augmented.passive_force(q, qd), updated.passive_force(q, qd))
    jax.clear_caches()


def test_material_bulk_updates_preserve_ownership():
    model = _mechanics_model(nonlinear=False)
    bulk = model.update_link_params(length=jnp.array([0.39]))
    assert_allclose(bulk.stiffness_matrix(), 1.3 * model.stiffness_matrix(), rtol=1e-12)
    assert isinstance(bulk.params.segments[0].link.material, IsotropicMaterial)
    assert bulk.params.segments[0].link.stiffness is None
    with pytest.raises(ValueError, match=r"Update link.material"):
        model.update_link_params(stiffness=jnp.ones((1, 3, 3)))
    material = SectionalLinearMaterial(elastic=jnp.eye(6))
    assert_allclose(material.viscous, jnp.zeros((6, 6)))


def _reference_bending_field(kind, x, q):
    """NumPy formulas independent of the production field and derivative code."""
    if kind == "linear":
        return q[0] + q[1] * x, onp.array([1.0, x])
    if kind == "sum":
        value, derivative = _reference_bending_field("gaussian", x, q[1:])
        return q[0] + value, onp.concatenate(([1.0], derivative))
    amplitude, shape, center = q
    delta = x - center
    if kind == "sigmoid":
        value = 1 / (1 + onp.exp(shape * delta))
        derivative = onp.array(
            [
                value,
                -amplitude * delta * value * (1 - value),
                amplitude * shape * value * (1 - value),
            ]
        )
    else:
        assert kind == "gaussian"
        value = onp.exp(-((shape * delta) ** 2))
        derivative = onp.array(
            [
                value,
                -2 * amplitude * shape * delta**2 * value,
                2 * amplitude * shape**2 * delta * value,
            ]
        )
    return amplitude * value, derivative


def _reference_bending_model(kind, points=12, *, gravity=True, damping=0.03):
    fields = {
        "linear": FixedBasisStrainParameterization(
            family="monomial", components=("kappa_y",), order=1
        ),
        "sigmoid": SigmoidStrainParameterization(components=("kappa_y",)),
        "gaussian": GaussianPulseStrainParameterization(components=("kappa_y",)),
        "sum": SumStrainParameterization(
            FixedBasisStrainParameterization(components=("kappa_y",)),
            GaussianPulseStrainParameterization(components=("kappa_y",)),
        ),
    }
    return GVS.from_segments(
        [
            GVSSegment(
                joint=JointSpec.fixed(),
                link=LinkSpec.circular(
                    length=0.4,
                    radius=0.02,
                    density=1000.0,
                    reference_strain=[0, 0, 0, 1, 0, 0],
                    material=IsotropicMaterial(
                        young_modulus=2000.0,
                        shear_modulus=1000.0,
                        material_damping_coefficient=damping,
                    ),
                ),
                strain_parameterization=fields[kind],
                num_gauss_points=points,
            )
        ],
        backend="jax",
        base_pose=spatial_base_pose(),
        gravity=jnp.array([0.0, 0.0, -9.81 if gravity else 0.0]),
        scale_rotational_basis_by_length=False,
    )


def _reference_bending_state(kind):
    return onp.array(
        {
            "linear": [0.8, -0.3],
            "sigmoid": [1.1, 5.0, 0.4],
            "gaussian": [1.1, 5.0, 0.4],
            "sum": [0.2, 1.1, 5.0, 0.4],
        }[kind]
    )


def _independent_bending_integrals(kind, q):
    """Integrate planar rod geometry/sensitivities and physical energies in SciPy.

    No production strain, SE(3), quadrature, inertia or material helpers are used.
    Independent 80-point Gauss quadrature integrates the adaptive ODE solution.
    """
    length, radius, density, young = 0.4, 0.02, 1000.0, 2000.0
    area, second = onp.pi * radius**2, onp.pi * radius**4 / 4
    n = len(q)

    def rhs(s, state):
        theta = state[0]
        theta_q = state[3 : 3 + n]
        curvature, column = _reference_bending_field(kind, s / length, q)
        return onp.concatenate(
            (
                [curvature, onp.cos(theta), -onp.sin(theta)],
                column,
                -onp.sin(theta) * theta_q,
                -onp.cos(theta) * theta_q,
            )
        )

    points, weights = onp.polynomial.legendre.leggauss(80)
    points, weights = length * (points + 1) / 2, length * weights / 2
    solution = solve_ivp(
        rhs,
        (0, length),
        onp.zeros(3 + 3 * n),
        method="DOP853",
        rtol=2e-12,
        atol=2e-14,
        dense_output=True,
    )
    assert solution.success
    values = solution.sol(points).T
    angular = values[:, 3 : 3 + n]
    jx, jz = values[:, 3 + n : 3 + 2 * n], values[:, 3 + 2 * n :]
    mass = density * (
        area * (jx.T @ (weights[:, None] * jx) + jz.T @ (weights[:, None] * jz))
        + second * angular.T @ (weights[:, None] * angular)
    )
    curvature, columns = zip(
        *(_reference_bending_field(kind, s / length, q) for s in points), strict=True
    )
    curvature, columns = onp.asarray(curvature), onp.asarray(columns)
    elastic = young * second * columns.T @ (weights * curvature)
    # Scalar Kelvin–Voigt viscosity gives bending viscosity 3 * eta * I.
    damping = 3 * 0.03 * second * columns.T @ (weights[:, None] * columns)
    gravity = density * area * 9.81 * (weights @ jz)
    energies = onp.array(
        [
            density * area * 9.81 * (weights @ values[:, 2]),
            0.5 * young * second * (weights @ curvature**2),
        ]
    )
    tip = solution.sol(length)
    pose = onp.eye(4)
    c, s = onp.cos(tip[0]), onp.sin(tip[0])
    pose[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    pose[:3, 3] = [tip[1], 0, tip[2]]
    jacobian = onp.zeros((6, n))
    jacobian[1] = tip[3 : 3 + n]
    jacobian[3] = tip[3 + n : 3 + 2 * n]
    jacobian[5] = tip[3 + 2 * n :]
    return mass, gravity, elastic, damping, energies, pose, jacobian


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["linear", "sigmoid", "gaussian", "sum"])
def test_dynamics_against_independent_spatial_integrals(kind):
    """Check continuum dynamics, not only agreement between discrete backends."""
    rng = onp.random.default_rng(722)
    q = _reference_bending_state(kind)
    q += rng.uniform(-0.03, 0.03, q.size)
    qd = rng.uniform(-0.2, 0.2, q.size)
    acceleration = rng.uniform(-0.1, 0.1, q.size)
    mass, gravity, elastic, damping, energies, pose, jacobian = (
        _independent_bending_integrals(kind, q)
    )
    # Euler-Lagrange velocity bias from independent mass derivatives. Two step
    # sizes bound finite-difference error separately from spatial discretization.
    biases = []
    for h in (2e-4, 1e-4):
        dm = onp.stack(
            [
                (
                    _independent_bending_integrals(kind, q + h * d)[0]
                    - _independent_bending_integrals(kind, q - h * d)[0]
                )
                / (2 * h)
                for d in onp.eye(q.size)
            ],
            axis=-1,
        )
        biases.append(
            onp.einsum("ijk,j,k->i", dm, qd, qd)
            - 0.5 * onp.einsum("jki,j,k->i", dm, qd, qd)
        )
    assert_allclose(biases[0], biases[1], rtol=2e-6, atol=2e-11)
    bias = biases[-1]
    errors = []
    for points in (6, 18):
        model = _reference_bending_model(kind, points)
        m, c, g = model.dynamics_terms(jnp.asarray(q), jnp.asarray(qd))
        actual = (
            m,
            c,
            g,
            model.elastic_force(q),
            model.damping_matrix(q),
            jnp.array([model.gravitational_energy(q), model.elastic_energy(q)]),
            model.forward_kinematics(q, model.length),
            model.jacobian(q, model.length),
        )
        expected = (mass, bias, gravity, elastic, damping, energies, pose, jacobian)
        errors.append(
            onp.array(
                [
                    onp.linalg.norm(a - b) / max(onp.linalg.norm(b), 1e-9)
                    for a, b in zip(actual, expected, strict=True)
                ]
            )
        )
        if points == 18:
            for a, b in zip(actual, expected, strict=True):
                assert_allclose(a, b, rtol=3e-4, atol=2e-8)
            effort = mass @ acceleration + bias + gravity + elastic + damping @ qd
            assert_allclose(
                model.inverse_dynamics(q, qd, acceleration),
                effort,
                rtol=3e-4,
                atol=2e-8,
            )
        jax.clear_caches()
    # Linear curvature is already accurately resolved by the coarse grid;
    # require refinement only for components above the reference error floor.
    unresolved = errors[0] > 2e-7
    assert onp.all(errors[1][unresolved] < 0.3 * errors[0][unresolved])


@pytest.mark.parametrize("kind", ["linear", "sigmoid", "gaussian", "sum"])
def test_parameterized_physical_identities_and_directional_differences(kind):
    model = _reference_bending_model(kind)
    q = jnp.asarray(_reference_bending_state(kind))
    rng = onp.random.default_rng(837)
    for _ in range(2):
        q = q + jnp.asarray(rng.uniform(-0.02, 0.02, q.size))
        qd = jnp.asarray(rng.uniform(-0.1, 0.1, q.size))
        m, c, g = model.dynamics_terms(q, qd)
        assert_allclose(m, m.T, atol=1e-13)
        assert onp.linalg.eigvalsh(m).min() > 0
        assert_allclose(
            jax.hessian(lambda v, q=q: model.kinetic_energy(q, v))(qd), m, atol=1e-12
        )
        md = jax.jvp(model.inertia_matrix, (q,), (qd,))[1]
        assert_allclose(qd @ c, 0.5 * qd @ md @ qd, rtol=2e-8, atol=1e-12)
        assert_allclose(
            jax.grad(model.gravitational_energy)(q), g, rtol=2e-9, atol=1e-12
        )
        assert_allclose(
            jax.grad(model.elastic_energy)(q), model.elastic_force(q), atol=1e-12
        )
        d = model.damping_matrix(q)
        assert_allclose(d, d.T, atol=1e-13)
        assert float(qd @ d @ qd) >= 0
        acceleration = 0.2 * qd
        effort = model.inverse_dynamics(q, qd, acceleration)
        result = model.forward_dynamics(0.0, model.pack_state(q, qd), (None, effort))
        assert_allclose(result[q.size :], acceleration, rtol=2e-5, atol=2e-7)
        # Random directions and cotangents avoid cancellation in all-ones seeds.
        direction = jnp.asarray(rng.normal(size=q.size))
        cotangent = jnp.asarray(rng.normal(size=q.size))

        def function(x, qd=qd, acceleration=acceleration):
            return model.inverse_dynamics(x, qd, acceleration)

        with custom_jvp_mode(False):
            ad = jax.jvp(function, (q,), (direction,))[1]
        with custom_jvp_mode(True):
            analytical = jax.jvp(function, (q,), (direction,))[1]
            reverse = jax.vjp(function, q)[1](cotangent)[0]
        assert_allclose(analytical, ad, rtol=2e-8, atol=1e-11)
        assert_allclose(cotangent @ analytical, reverse @ direction, atol=1e-11)
        for h in (2e-4, 1e-4):
            finite = (function(q + h * direction) - function(q - h * direction)) / (
                2 * h
            )
            assert_allclose(analytical, finite, rtol=3e-5, atol=3e-9)
    jax.clear_caches()


@pytest.mark.parametrize("kind", ["sigmoid", "gaussian"])
def test_parameterized_degenerate_coordinates_and_localized_shapes(kind):
    model = _reference_bending_model(kind)
    # Vanishing amplitude or shape makes some coordinates unobservable; a
    # finite strain/pose must not be mistaken for an invertible mass matrix.
    for q in (jnp.array([0.0, 5.0, 0.4]), jnp.array([0.8, 0.0, 0.4])):
        assert onp.isfinite(model.forward_kinematics(q, model.length)).all()
        mass = onp.asarray(model.inertia_matrix(q))
        assert onp.isfinite(mass).all()
        assert onp.linalg.matrix_rank(mass, tol=1e-12) < q.size
    for center in (0.04, 0.96):
        q = onp.array([1.0, 35.0, center])
        reference = _independent_bending_integrals(kind, q)
        errors = []
        for points in (8, 32):
            fine = _reference_bending_model(kind, points)
            actual = fine.forward_kinematics(q, fine.length)
            errors.append(onp.linalg.norm(actual - reference[-2]))
        assert errors[1] < errors[0] / 4
        assert errors[1] < 1e-5
    field_type = (
        SigmoidStrainParameterization
        if kind == "sigmoid"
        else GaussianPulseStrainParameterization
    )
    child = field_type(components=("kappa_y",))
    overlapping = _field_robot(_field_segment(SumStrainParameterization(child, child)))
    repeated = jnp.tile(jnp.array([0.8, 5.0, 0.4]), 2)
    mass = onp.asarray(overlapping.inertia_matrix(repeated))
    assert onp.linalg.matrix_rank(mass, tol=1e-12) == 3
    assert_allclose(mass[:, :3], mass[:, 3:], atol=1e-13)
    # Extreme scales should remain finite even far outside the feature.
    field = model.params.segments[0].strain_parameterization
    for shape in (-1000.0, 1000.0):
        q = jnp.array([0.8, shape, 0.4])
        for s in (0.0, 0.4, 1.0):
            assert onp.isfinite(field.increment(s, q)).all()
            assert onp.isfinite(jax.jacfwd(field.increment, argnums=1)(s, q)).all()
    jax.clear_caches()


class _CoupledCoordinateStrain(StrainParameterization):
    linear: FixedBasisStrainParameterization
    axis: jax.Array

    @property
    def num_coordinates(self):
        return self.linear.num_coordinates

    @property
    def coordinate_names(self):
        return self.linear.coordinate_names

    def increment(self, s_normalized, q):
        return self.linear.increment(
            s_normalized, q + 0.2 * (self.axis @ q) ** 3 * self.axis
        )


@pytest.mark.parametrize("second_points", [5, 6])
def test_coupled_coordinate_transform_in_a_moving_joint_chain(second_points):
    """Off-diagonal chart derivatives and acceleration bias compose across links."""
    linear = FixedBasisStrainParameterization(
        components=("sigma_x", "kappa_y", "kappa_z")
    )
    axis = jnp.array([0.3, 0.7, -0.4])
    field = _CoupledCoordinateStrain(linear, axis)

    def build(parameterization):
        return _field_robot(
            _field_segment(parameterization, joint=JointSpec.revolute(axis="z")),
            _field_segment(
                parameterization,
                length=0.2,
                points=second_points,
                joint=JointSpec.prismatic(axis="y"),
            ),
        )

    model, reference = build(field), build(linear)
    q = jnp.array([0.1, 0.02, 0.2, -0.15, 0.03, 0.01, -0.1, 0.2])
    qd = jnp.linspace(-0.1, 0.12, q.size)
    r, transform, bias = q, jnp.eye(q.size), jnp.zeros_like(q)
    for start in (1, 5):
        selection = slice(start, start + 3)
        projection = axis @ q[selection]
        r = r.at[selection].add(0.2 * projection**3 * axis)
        transform = transform.at[selection, selection].add(
            0.6 * projection**2 * jnp.outer(axis, axis)
        )
        bias = bias.at[selection].set(
            1.2 * projection * (axis @ qd[selection]) ** 2 * axis
        )
    mr, cr, gr = reference.dynamics_terms(r, transform @ qd)
    m, c, g = model.dynamics_terms(q, qd)
    assert_allclose(m, transform.T @ mr @ transform, rtol=2e-9, atol=2e-12)
    assert_allclose(c, transform.T @ (cr + mr @ bias), rtol=2e-8, atol=2e-12)
    assert_allclose(g, transform.T @ gr, rtol=2e-9, atol=2e-12)
    assert_allclose(
        model.elastic_force(q), transform.T @ reference.elastic_force(r), atol=2e-12
    )
    assert_allclose(model.elastic_energy(q), reference.elastic_energy(r), atol=2e-12)
    for s in (0.0, 0.19, 0.3, 0.41, 0.5):
        assert_allclose(
            model.forward_kinematics(q, s),
            reference.forward_kinematics(r, s),
            atol=2e-12,
        )
        assert_allclose(
            model.jacobian(q, s), reference.jacobian(r, s) @ transform, atol=2e-12
        )
    jax.clear_caches()


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["linear", "sigmoid", "gaussian", "sum"])
@pytest.mark.parametrize("damped", [False, True])
def test_parameterized_trajectory_energy_balance(kind, damped):
    """Physical energy balance converges with an independently written integrator."""
    model = _reference_bending_model(
        kind, gravity=False, damping=5.0 if damped else 0.0
    )
    q = jnp.asarray(_reference_bending_state(kind))
    qd = jnp.linspace(-0.1, 0.1, q.size)
    initial = model.pack_state(q, qd)
    energy = jax.jit(lambda y: model.total_energy(y[: q.size], y[q.size :]))
    rhs = jax.jit(lambda y: model.forward_dynamics(0.0, y))
    dissipated = jax.jit(
        lambda y: y[q.size :] @ model.damping_matrix(y[: q.size]) @ y[q.size :]
    )
    initial_energy = float(energy(initial))
    errors = []
    for steps in (20, 40):
        dt = 0.002 / steps
        state, loss = initial, 0.0
        for _ in range(steps):
            midpoint = state + 0.5 * dt * rhs(state)
            loss += dt * float(dissipated(midpoint))
            state = state + dt * rhs(midpoint)
        final_energy = float(energy(state))
        assert onp.isfinite(state).all()
        errors.append(abs(final_energy + loss - initial_energy) / initial_energy)
        if damped:
            assert loss > 0
            assert final_energy < initial_energy
    assert errors[1] < max(0.4 * errors[0], 2e-10)
    assert errors[1] < 1e-4
    jax.clear_caches()


@pytest.mark.slow
def test_floating_parameterized_momentum_and_energy_convergence():
    """Internal deformation conserves world momentum without external loads."""
    model = _mechanics_model(
        floating=True,
        material=SectionalLinearMaterial(elastic=0.002 * jnp.eye(6)),
    )
    model = model.with_params(model.params.replace(gravity=jnp.zeros(3)))
    q, qd = _mechanics_state(model)
    q = model.normalize_configuration(q)
    initial = model.pack_state(q, qd)
    nq = model.num_coordinates

    @jax.jit
    def invariants(state):
        q, qd = state[:nq], state[nq:]
        poses, jacobian, _ = model.integration_kinematics(q, qd)
        local_momentum = model.weighted_inertias * (jacobian @ qd)
        rotation, position = poses[..., :3, :3], poses[..., :3, 3]
        linear = (rotation @ local_momentum[..., 3:, None])[..., 0]
        angular = (rotation @ local_momentum[..., :3, None])[..., 0] + jnp.cross(
            position, linear
        )
        return jnp.concatenate(
            (
                jnp.sum(angular, axis=(0, 1)),
                jnp.sum(linear, axis=(0, 1)),
                model.total_energy(q, qd)[None],
            )
        )

    rhs = jax.jit(lambda state: model.forward_dynamics(0.0, state))
    expected = invariants(initial)
    # Check the instantaneous balance before introducing time integration error.
    rate = jax.jvp(invariants, (initial,), (rhs(initial),))[1]
    assert_allclose(rate, 0.0, atol=2e-10)
    errors = []
    for steps in (10, 20):
        dt = 0.02 / steps
        state = initial
        for _ in range(steps):
            midpoint = state + dt / 2 * rhs(state)
            state = state + dt * rhs(midpoint)
            state = state.at[:nq].set(model.normalize_configuration(state[:nq]))
        errors.append(onp.abs(invariants(state) - expected))
    assert onp.all(errors[1] < onp.maximum(0.4 * errors[0], 2e-12))
    assert_allclose(invariants(state), expected, rtol=2e-5, atol=2e-8)
    jax.clear_caches()


@pytest.mark.parametrize("configuration_dependent", [False, True])
@pytest.mark.parametrize("floating", [False, True])
def test_explicit_inertia_assembly_matches_inverse_dynamics(
    configuration_dependent, floating
):
    """Both user-selected assemblies satisfy the same independent force balance."""
    from soromox.systems.gvs import _dynamics

    model = _mechanics_model(
        nonlinear=configuration_dependent, floating=floating, full=True
    )
    q, qd = _mechanics_state(model)
    qdd = jnp.linspace(-0.02, 0.04, model.num_velocities)
    expected = _dynamics.inverse_dynamics(model, q, qd, qdd)
    results = []
    for assembly in ("auto", "recursive", "projection"):
        selected = GVS(
            model.params,
            model.structure,
            backend="jax",
            floating_base=floating,
            base_pose=None if floating else model.fixed_base_pose,
            backend_params=GVSBackendParams(
                warp_block_dim=64, jax_inertia_assembly=assembly
            ),
        )
        terms = _dynamics.assemble_dynamics_terms(selected, q, qd)
        assert_allclose(
            terms[0] @ qdd + terms[1] + terms[2], expected, rtol=2e-10, atol=2e-11
        )
        results.append(terms)
    for terms in results[1:]:
        for actual, reference in zip(terms, results[0], strict=True):
            assert_allclose(actual, reference, rtol=2e-10, atol=2e-11)
