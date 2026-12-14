"""General sectional and attached-body inertia across spatial PCS/GVS backends."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from soromox.systems import (
    GVS,
    PCS,
    FixedBasisStrainParameterization,
    GVSSegment,
    JointSpec,
    LinkSpec,
    PCSStructure,
    PlanarPCS,
    PlanarPCSStructure,
    spatial_inertia,
)
from soromox.systems.components import ContinuumLinkParams, CrossSectionParams

jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize("double", [False, True])
@pytest.mark.parametrize("dimension", [3, 6])
@pytest.mark.parametrize(
    ("field", "sampled"),
    [("tip_inertia", False), ("sectional_inertia", False), ("sectional_inertia", True)],
)
def test_inertia_validation_handles_roundoff_at_each_matrix_scale(
    double, dimension, field, sampled
):
    with jax.enable_x64(double):
        scales = jnp.array([0.0, 1e-6, 1.0, 1e6])
        center = jnp.array([0.01, 0.02] if dimension == 3 else [0.01, 0.02, 0.03])
        rotation = jnp.array(0.0) if dimension == 3 else jnp.zeros((3, 3))
        point_masses = spatial_inertia(0.04 * scales, center, rotation)
        # Include a zero sample alongside each offset point mass.
        inertias = (
            jnp.stack((jnp.zeros_like(point_masses), point_masses), axis=1)
            if sampled
            else point_masses
        )
        link = ContinuumLinkParams(
            length=jnp.full(4, 0.12),
            density=jnp.full(4, 1000.0),
            reference_strain=jnp.zeros((4, dimension)),
            cross_section=CrossSectionParams(coefficients=jnp.full((4, 1), 0.02)),
            stiffness=jnp.broadcast_to(jnp.eye(dimension), (4, dimension, dimension)),
            damping=jnp.zeros((4, dimension, dimension)),
            **{field: inertias},
        )
        # Validation must accept the matrix without perturbing its zero modes.
        assert_allclose(getattr(link, field), inertias, rtol=0, atol=0)
        link.replace(**{field: inertias})

        for index in (1, 2, 3):
            # A negative principal rotational inertia is invalid at every scale,
            # even when other matrices in the batch have much larger masses.
            invalid = jnp.diag(
                jnp.full(dimension, 0.04 * scales[index]).at[0].multiply(-0.001)
            )
            changed = (
                inertias.at[index, 1].set(invalid)
                if sampled
                else inertias.at[index].set(invalid)
            )
            with pytest.raises(
                ValueError, match=f"{field} must be positive semidefinite"
            ):
                link.replace(**{field: changed})


def make_model(family, floating=False):
    dimension = 3 if family == "planar" else 6
    links = [
        LinkSpec.circular(
            length=length,
            radius=0.02,
            density=1000.0,
            stiffness=jnp.eye(dimension),
            damping=jnp.eye(dimension) * 0.01,
            reference_strain=[0.0, 1.0, 0.0]
            if dimension == 3
            else [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        )
        for length in (0.12, 0.08)
    ]
    if family == "planar":
        model = PlanarPCS.from_links(
            links,
            structure=PlanarPCSStructure(num_gauss_points=5),
            floating_base=floating,
        )
    elif family == "pcs":
        model = PCS.from_links(
            links, structure=PCSStructure(num_gauss_points=5), floating_base=floating
        )
    else:
        segments = [
            GVSSegment(
                link=link,
                joint=JointSpec(type="fixed"),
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
                    order=0,
                ),
                num_gauss_points=5,
            )
            for link in links
        ]
        model = GVS.from_segments(segments, floating_base=floating)
    section = spatial_inertia(
        jnp.array([0.2, 0.3]),
        jnp.array([[0.001, 0.004, -0.002], [-0.002, 0.003, 0.005]]),
        jnp.tile(jnp.diag(jnp.array([2e-4, 1e-4, 1.5e-4]))[None], (2, 1, 1)),
    )
    tip = spatial_inertia(
        jnp.array([0.04, 0.08]),
        jnp.array([[0.01, -0.012, 0.003], [0.015, 0.02, -0.01]]),
        jnp.tile(jnp.diag(jnp.array([1e-5, 2e-5, 3e-5]))[None], (2, 1, 1)),
    )
    if dimension == 3:
        section = spatial_inertia(
            jnp.array([0.2, 0.3]),
            jnp.array([[0.004, -0.002], [0.003, 0.005]]),
            jnp.array([1e-4, 2e-4]),
        )
        tip = spatial_inertia(
            jnp.array([0.04, 0.08]),
            jnp.array([[-0.012, 0.003], [0.02, -0.01]]),
            jnp.array([2e-5, 3e-5]),
        )
    return model.update_link_params(sectional_inertia=section, tip_inertia=tip)


@pytest.mark.parametrize("family", ["pcs", "gvs", "planar"])
@pytest.mark.parametrize("floating", [False, True])
def test_full_inertia_energy_consistency_and_backend_agreement(family, floating):
    model = make_model(family, floating)
    internal = jnp.linspace(-0.12, 0.16, model.num_internal_dofs)
    if floating:
        base = (
            jnp.array([0.15, 0.02, -0.04])
            if family == "planar"
            else jnp.array([0.1, -0.15, 0.05, 1.0, 0.02, -0.03, 0.04])
        )
        q = model.normalize_configuration(jnp.concatenate((base, internal)))
    else:
        q = internal
    v = jnp.linspace(0.07, -0.11, model.num_velocities)
    M, b, G = model.dynamics_terms(q, v, backend="jax")
    assert_allclose(M, model.inertia_matrix(q), atol=1e-12)
    C = model.coriolis_matrix(q, v)
    assert_allclose(b, C @ v, atol=1e-11)
    qdot = model.configuration_derivative(q, v)
    mapping = jax.jacfwd(lambda vel: model.configuration_derivative(q, vel))(
        jnp.zeros_like(v)
    )
    assert_allclose(G, mapping.T @ jax.grad(model._gravitational_energy)(q), atol=1e-10)
    Mdot = jax.jvp(model.inertia_matrix, (q,), (qdot,))[1]
    assert_allclose(v @ b, 0.5 * v @ Mdot @ v, atol=1e-11)
    assert np.linalg.eigvalsh(M).min() > 0
    if jax.default_backend() == "gpu":
        for actual, expected in zip(
            model.dynamics_terms(q, v, backend="warp"), (M, b, G)
        ):
            assert_allclose(actual, expected, rtol=2e-8, atol=2e-11)


@pytest.mark.parametrize("family", ["pcs", "gvs", "planar"])
def test_updates_reuse_compilation_and_zero_tip_can_be_activated(family):
    model = make_model(family)
    zero = model.update_link_params(
        tip_inertia=jnp.zeros_like(
            (
                model.params._pack(model.structure).link
                if hasattr(model.params, "segments")
                else model.params.link
            ).tip_inertia
        )
    )
    traces = []

    @eqx.filter_jit
    def evaluate(robot):
        traces.append(True)
        q = jnp.full(robot.num_coordinates, 0.03)
        return robot.dynamics_terms(q, q * 0.1)

    baseline = evaluate(zero)
    changed = evaluate(model)
    assert len(traces) == 1
    assert np.linalg.norm(changed[0] - baseline[0]) > 0
    update = model.update_link_params(
        sectional_inertia=1.3
        * (
            model.params._pack(model.structure).link
            if hasattr(model.params, "segments")
            else model.params.link
        ).sectional_inertia
    )
    evaluate(update)
    assert len(traces) == 1


@pytest.mark.parametrize("family", ["pcs", "gvs", "planar"])
def test_sampled_section_inertia_and_parameter_gradients(family):
    model = make_model(family)
    sections = (
        model.params._pack(model.structure).link
        if hasattr(model.params, "segments")
        else model.params.link
    ).sectional_inertia[:, None] * jnp.linspace(0.7, 1.3, 5)[None, :, None, None]
    model = model.update_link_params(sectional_inertia=sections)
    q = jnp.full(model.num_coordinates, 0.04)
    v = jnp.linspace(-0.1, 0.13, model.num_velocities)
    expected = model.dynamics_terms(q, v, backend="jax")
    if jax.default_backend() == "gpu":
        actual = model.dynamics_terms(q, v, backend="warp")
        for x, y in zip(actual, expected):
            assert_allclose(x, y, rtol=2e-8, atol=2e-11)

    def kinetic(scale):
        updated = model.update_link_params(sectional_inertia=scale * sections)
        return 0.5 * v @ updated.inertia_matrix(q) @ v

    derivative = jax.grad(kinetic)(jnp.array(1.0))
    assert_allclose(derivative, kinetic(1.0) - kinetic(0.0), rtol=1e-10, atol=1e-14)


def test_spatial_inertia_matches_rigid_body_kinetic_energy():
    for planar in (False, True):
        mass = jnp.array([0.2, 0.5])
        center = jnp.array([0.01, -0.02]) if planar else jnp.array([0.01, -0.02, 0.03])
        rotation = (
            jnp.array(2e-4) if planar else jnp.diag(jnp.array([1e-4, 2e-4, 3e-4]))
        )
        matrix = spatial_inertia(mass, center, rotation)
        if planar:
            velocity = jnp.array([0.7, 0.2, -0.1])
            center_velocity = velocity[1:] + velocity[0] * jnp.array(
                [-center[1], center[0]]
            )
            rotational_energy = rotation * velocity[0] ** 2
        else:
            velocity = jnp.array([0.7, -0.5, 0.3, 0.2, -0.1, 0.4])
            center_velocity = velocity[3:] + jnp.cross(velocity[:3], center)
            rotational_energy = velocity[:3] @ rotation @ velocity[:3]
        assert_allclose(
            jnp.einsum("i,nij,j->n", velocity, matrix, velocity),
            rotational_energy + mass * (center_velocity @ center_velocity),
            atol=1e-14,
        )


def test_gvs_full_inertia_with_joint_rigid_link_and_quadrature_padding():
    link = LinkSpec.circular(
        length=0.1,
        radius=0.02,
        density=1000.0,
        young_modulus=1e5,
        poisson_ratio=0.3,
        reference_strain=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
    )
    segments = [
        GVSSegment(
            link=link,
            joint=JointSpec(type="revolute", axis="z"),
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
                order=0,
            ),
            num_gauss_points=5,
        ),
        GVSSegment(
            link=link,
            joint=JointSpec(type="fixed"),
            strain_parameterization=FixedBasisStrainParameterization(
                family="legendre", strain_components=(), order=0
            ),
            num_gauss_points=7,
        ),
    ]
    model = GVS.from_segments(segments)
    tip = spatial_inertia(
        jnp.array([0.02, 0.05]), jnp.array([0.01, 0.02, -0.01]), jnp.eye(3) * 1e-5
    )
    model = model.update_link_params(tip_inertia=tip)
    q = jnp.linspace(-0.1, 0.2, model.num_coordinates)
    v = jnp.linspace(0.07, -0.13, model.num_velocities)
    M, bias, gravity = model.dynamics_terms(q, v, backend="jax")
    assert_allclose(gravity, jax.grad(model._gravitational_energy)(q), atol=1e-11)
    assert_allclose(
        v @ bias, 0.5 * v @ jax.jvp(model.inertia_matrix, (q,), (v,))[1] @ v, atol=1e-11
    )
    if jax.default_backend() == "gpu":
        for actual, expected in zip(
            model.dynamics_terms(q, v, backend="warp"), (M, bias, gravity)
        ):
            assert_allclose(actual, expected, rtol=2e-8, atol=2e-11)


@pytest.mark.parametrize("family", ["pcs", "gvs", "planar"])
def test_partial_sectional_overrides_preserve_geometry_density_updates(family):
    from soromox.systems.components.inertia import sectional_inertias

    model = make_model(family)
    partial = model.update_link_params(sectional_inertia_mask=jnp.array([True, False]))
    # Use the shared resolver on known section geometry to test planar/spatial
    # broadcasting independently of each backend's cached quadrature layout.
    d = (
        model.params._pack(model.structure).link
        if hasattr(model.params, "segments")
        else model.params.link
    ).reference_strain.shape[1]
    geometry = jnp.broadcast_to(jnp.eye(d), (2, 5, d, d))
    resolved = sectional_inertias(
        (
            partial.params._pack(partial.structure).link
            if hasattr(partial.params, "segments")
            else partial.params.link
        ),
        geometry,
    )
    assert_allclose(
        resolved[0],
        jnp.broadcast_to(
            (
                model.params._pack(model.structure).link
                if hasattr(model.params, "segments")
                else model.params.link
            ).sectional_inertia[0],
            (5, d, d),
        ),
    )
    assert_allclose(resolved[1], geometry[1])
    changed = partial.update_link_params(
        density=2
        * (
            partial.params._pack(partial.structure).link
            if hasattr(partial.params, "segments")
            else partial.params.link
        ).density
    )
    q = jnp.zeros(partial.num_internal_dofs)
    all_geometric = model.update_link_params(sectional_inertia=None)
    # Only the unmasked second link responds to density updates.
    second_only = all_geometric.update_link_params(
        density=(
            all_geometric.params._pack(all_geometric.structure).link
            if hasattr(all_geometric.params, "segments")
            else all_geometric.params.link
        )
        .density.at[1]
        .multiply(2)
    )
    assert_allclose(
        changed.inertia_matrix(q) - partial.inertia_matrix(q),
        second_only.inertia_matrix(q) - all_geometric.inertia_matrix(q),
        rtol=1e-10,
        atol=1e-12,
    )


@pytest.mark.parametrize("floating", [False, True])
@pytest.mark.parametrize("scale", [0.0, 1e-8, 0.05])
def test_compact_pcs_motion_preparation_preserves_second_derivatives(floating, scale):
    """Compare fused cell operators with the general motion-subspace calculation."""
    from soromox import custom_jvp_mode
    from soromox.systems import _inertia_derivatives
    from soromox.systems.pcs import _spatial

    model = make_model("pcs", floating)
    q = jnp.full(model.num_internal_dofs, scale)
    if floating:
        # Include a non-unit stored quaternion to test normalization derivatives.
        q = jnp.concatenate((jnp.array([0.2, -0.3, 0.1, 2.0, 0.0, 0.0, 0.0]), q))
    velocity = jnp.linspace(-0.03, 0.04, model.num_velocities)
    direction = (jnp.linspace(0.01, -0.02, q.size), jnp.ones_like(velocity) * 0.03)

    def fused(configuration, speed):
        nodes, initial = _spatial.prepare(model, configuration, speed)
        return (
            nodes.inverse_adjoints,
            nodes.subspaces,
            nodes.velocities,
            nodes.biases,
            initial,
        )

    def general(configuration, speed):
        operators, _, _ = model._inertial_derivative_nodes(
            configuration, speed, jnp.zeros_like(speed)
        )
        motion, base, _ = _inertia_derivatives.root_state(
            model,
            configuration,
            speed,
            jnp.zeros_like(speed),
            jnp.zeros((configuration.size, 1)),
            jnp.zeros((speed.size, 1)),
        )
        base_j = jnp.zeros((6, speed.size), dtype=configuration.dtype)
        if floating:
            base_j = base_j.at[:, :6].set(base)
        return (
            operators[0],
            operators[0] @ operators[1],
            jnp.einsum("nij,nj->ni", operators[0], operators[10]),
            jnp.einsum("nij,nj->ni", operators[0], operators[11]),
            (base_j, *motion[:3]),
        )

    def evaluate(fn):
        def first(configuration, speed):
            return jax.jvp(fn, (configuration, speed), direction)[1]

        return (
            fn(q, velocity),
            first(q, velocity),
            jax.jvp(first, (q, velocity), direction)[1],
        )

    with custom_jvp_mode(False):
        actual = jax.jit(lambda: evaluate(fused))()
        expected = jax.jit(lambda: evaluate(general))()
    for got, want in zip(
        jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True
    ):
        assert_allclose(got, want, rtol=1e-7, atol=2e-8)
    jax.clear_caches()


@pytest.mark.parametrize("analytical", [False, True])
def test_floating_pcs_squared_loss_hessian_matches_high_precision(analytical):
    """Protect sensitive quaternion derivatives from world-frame solve cancellation.

    References use 75-digit arithmetic, independent Taylor-exponential body
    Jacobian quadrature, and a dense solve. Quaternion gradients use complex
    steps; Hessian-vector entries use fourth-order differences of those gradients.
    Reducing the difference step from 1e-4 to 1e-5 changes entries by under 6e-10.
    The largest full Hessian-vector entry is about 9e13; the quaternion entries
    below are much smaller and must satisfy the original componentwise tolerance.
    """
    from soromox import custom_jvp_mode

    model = make_model("pcs", True).with_inertia_solver("spatial")
    q = model.normalize_configuration(
        jnp.concatenate(
            (
                jnp.array([0.1, -0.15, 0.05, 1.0, 0.02, -0.03, 0.04]),
                jnp.linspace(-0.12, 0.16, model.num_internal_dofs),
            )
        )
    )
    velocity = jnp.linspace(0.07, -0.11, model.num_velocities)
    state = model.pack_state(q, velocity)
    control = jnp.linspace(0.001, 0.002, model.num_actuators)
    direction = jnp.sin(jnp.arange(state.size))
    direction = direction / jnp.linalg.norm(direction)
    gradient_reference = jnp.array(
        [
            -318565.12696433122,
            283511.02278944484,
            33383.58709685654,
            72713.99226055878,
        ]
    )
    hvp_reference = jnp.array(
        [
            -298674.92879674716,
            -449393.60968239291,
            288922.56335642975,
            -118110.09117097552,
        ]
    )

    def loss(value):
        return jnp.sum(
            model.forward_dynamics(0.0, value, (control,), backend="jax") ** 2
        )

    jax.clear_caches()
    with custom_jvp_mode(analytical):
        gradient, hvp = jax.jit(
            lambda value: jax.jvp(jax.grad(loss), (value,), (direction,))
        )(state)
    assert_allclose(gradient[:4], gradient_reference, rtol=1e-7, atol=2e-5)
    assert_allclose(hvp[:4], hvp_reference, rtol=1e-7, atol=2e-5)
    jax.clear_caches()
