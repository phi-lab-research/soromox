"""Hollow GVS geometry drives inertia, constitutive matrices and rendering."""

from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import quad

from soromox.rendering.cross_sections import evaluate_cross_sections
from soromox.systems import (
    GVS,
    PCS,
    FixedBasisStrainParameterization,
    GVSSegment,
    IsotropicMaterialParams,
    JointSpec,
    LinearProfile,
    LinkSpec,
    PlanarPCS,
    RodConstitutiveLaw,
    SigmoidStrainParameterization,
    TorsionRodModel,
    TransverseShearRodModel,
)
from soromox.systems.components.cross_sections import (
    CrossSectionGeometry,
    section_properties,
)
from soromox.systems.components.inertia import sectional_inertias

jax.config.update("jax_enable_x64", True)

LENGTH, DENSITY, YOUNG, SHEAR, DAMPING = 0.3, 1200.0, 1e6, 4e5, 100.0
MATERIAL = IsotropicMaterialParams(
    young_modulus=YOUNG, shear_modulus=SHEAR, material_damping_coefficient=DAMPING
)


def link_spec(kind, *, wall=0.002, tapered=False):
    """Build a link specification with shared test material parameters.

    Args:
        kind: Circular, rectangular, or elliptical section family name.
        wall: Wall thickness in metres, or None for a solid section.
        tapered: Whether outer dimensions vary linearly from base to tip.

    Returns:
        A LinkSpec for the selected geometry and cavity.
    """
    kwargs = {
        "length": LENGTH,
        "density": DENSITY,
        "young_modulus": YOUNG,
        "shear_modulus": SHEAR,
        "material_damping_coefficient": DAMPING,
        "reference_strain": [0, 0, 0, 1, 0, 0],
    }
    if wall is not None:
        kwargs["constitutive_law"] = RodConstitutiveLaw(
            transverse_shear=TransverseShearRodModel.EFFECTIVE_AREA,
            torsion=TorsionRodModel.SAINT_VENANT,
        )
    if kind == "circular":
        return LinkSpec.circular(
            radius=LinearProfile(0.03, 0.02) if tapered else 0.03,
            wall_thickness=wall,
            **kwargs,
        )
    if kind == "rectangular":
        return LinkSpec.rectangular(
            height=LinearProfile(0.04, 0.03) if tapered else 0.04,
            width=LinearProfile(0.06, 0.05) if tapered else 0.06,
            wall_thickness=wall,
            **kwargs,
        )
    return LinkSpec.elliptical(
        semi_major=LinearProfile(0.03, 0.025) if tapered else 0.03,
        semi_minor=LinearProfile(0.02, 0.015) if tapered else 0.02,
        wall_thickness=wall,
        **kwargs,
    )


def model(*links):
    return GVS.from_segments(
        [
            GVSSegment(
                link=link,
                joint=JointSpec(type="fixed"),
                strain_parameterization=FixedBasisStrainParameterization(
                    family="monomial",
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
    )


def numerical_rectangle_shear(outer, inner):
    """Independent adaptive integration of the Jourawski energy definition."""
    shape = outer.shape
    result = []
    for dims, cavity in zip(
        np.reshape(outer, (-1, 2)), np.reshape(inner, (-1, 2)), strict=True
    ):
        areas = []
        for axis in [0, 1]:
            h, w = dims[axis], dims[1 - axis]
            hi, wi = cavity[axis], cavity[1 - axis]
            moment = (w * h**3 - wi * hi**3) / 12

            def integrand(u, w=w, h=h, wi=wi, hi=hi):
                q = w * (h**2 / 4 - u**2) / 2
                if u < hi / 2:
                    q -= wi * (hi**2 / 4 - u**2) / 2
                return q**2 / (w - (wi if u < hi / 2 else 0))

            energy = 2 * quad(integrand, 0, h / 2, points=[hi / 2], epsabs=1e-30)[0]
            areas.append(moment**2 / energy)
        result.append(areas)
    return np.asarray(result).reshape(shape)


def expected_properties(kind, outer, wall):
    """Compute geometry and sectional references for GVS assembly checks.

    Args:
        kind: Circular, rectangular, or elliptical section family name.
        outer: Outer dimensions in metres with section dimension on the last axis.
        wall: Wall thickness in metres, broadcastable over the section batch.

    Returns:
        Tuple (area, Iy, Iz, J, As_y, As_z). Areas are in square metres and moments and
        torsion are in metres to the fourth power. Elliptical mechanics use the
        separately tested section law.
    """
    if kind == "circular":
        nu = YOUNG / (2 * SHEAR) - 1
        radius = outer[..., 0]
        inner = radius - wall
        area = np.pi * (radius**2 - inner**2)
        iy = iz = np.pi / 4 * (radius**4 - inner**4)
        torsion = iy + iz
        ratio2 = (inner / radius) ** 2
        shear_y = shear_z = (
            area
            * 6
            * (1 + nu)
            * (1 + ratio2) ** 2
            / ((7 + 6 * nu) * (1 + ratio2) ** 2 + (20 + 12 * nu) * ratio2)
        )
    elif kind == "elliptical":
        a, b = outer[..., 0], outer[..., 1]
        ai, bi = a - wall, b - wall
        area = np.pi * (a * b - ai * bi)
        iy = np.pi / 4 * (a * b**3 - ai * bi**3)
        iz = np.pi / 4 * (a**3 * b - ai**3 * bi)
        law = RodConstitutiveLaw(
            TransverseShearRodModel.EFFECTIVE_AREA, TorsionRodModel.SAINT_VENANT
        )
        props = law.cross_section_properties(
            CrossSectionGeometry.ELLIPTICAL,
            outer,
            np.stack((ai, bi), axis=-1),
            poisson_ratio=YOUNG / (2 * SHEAR) - 1,
        )
        torsion = props.torsion_constant
        shear_y, shear_z = np.moveaxis(props.shear_areas, -1, 0)
    else:
        height, width = outer[..., 0], outer[..., 1]
        hi, wi = height - 2 * wall, width - 2 * wall
        area = height * width - hi * wi
        iy, iz = (
            (height * width**3 - hi * wi**3) / 12,
            (width * height**3 - wi * hi**3) / 12,
        )
        hm, wm = height - wall, width - wall
        torsion = 4 * (hm * wm) ** 2 / (2 * (hm + wm) / wall)
        torsion += 2 * (hm + wm) * wall**3 / 3
        shear_y, shear_z = np.moveaxis(
            numerical_rectangle_shear(outer, np.stack((hi, wi), axis=-1)), -1, 0
        )
    return area, iy, iz, torsion, shear_y, shear_z


@pytest.mark.parametrize("kind", ["circular", "rectangular", "elliptical"])
@pytest.mark.parametrize("tapered", [False, True])
def test_hollow_geometry_drives_all_sectional_mechanics(kind, tapered):
    """Verify that cavity geometry drives mass, material operators, and rendering.

    Args:
        kind: Cross-section family name.
        tapered: Whether to use linear dimension profiles.

    Returns:
        None. Assertions verify the expected numerical values or validation behavior.
    """
    wall = LinearProfile(0.002, 0.001) if tapered else 0.002
    robot = model(link_spec(kind, wall=wall, tapered=tapered))
    count = int(robot.num_integration_points[0])
    points = np.asarray(robot.integration_points[0, :count])
    sections = evaluate_cross_sections(robot, jnp.zeros(6), LENGTH * points)
    outer = np.stack([section.outer_dimensions for section in sections])
    thickness = 0.002 - 0.001 * points if tapered else np.full_like(points, 0.002)
    factor = 2 if kind == "rectangular" else 1
    assert_allclose(
        np.stack([s.inner_dimensions for s in sections]),
        outer - factor * thickness[:, None],
    )
    area, iy, iz, torsion, sy, sz = expected_properties(kind, outer, thickness)
    expected_mass = DENSITY * np.stack([iy + iz, iy, iz, area, area, area], axis=-1)
    assert_allclose(
        np.diagonal(robot.mass_matrices[0, :count], axis1=-2, axis2=-1), expected_mass
    )
    weights = LENGTH * np.asarray(robot.integration_weights[0, :count])
    stiffness = np.stack(
        [SHEAR * torsion, YOUNG * iy, YOUNG * iz, YOUNG * area, SHEAR * sy, SHEAR * sz],
        axis=-1,
    )
    damping = DAMPING * np.stack([torsion, 3 * iy, 3 * iz, 3 * area, sy, sz], axis=-1)
    assert_allclose(
        robot.params._pack(robot.structure).link.stiffness[0],
        np.diag(weights @ stiffness),
        atol=1e-12,
    )
    assert_allclose(
        robot.params._pack(robot.structure).link.damping[0],
        np.diag(weights @ damping),
        atol=1e-12,
    )
    assert all(s.contours(12).shape == (2, 12, 3) for s in sections)
    solid = model(link_spec(kind, wall=None, tapered=tapered))
    assert np.all(
        np.diagonal(robot.mass_matrices[0, :count], axis1=-2, axis2=-1)
        < np.diagonal(solid.mass_matrices[0, :count], axis1=-2, axis2=-1)
    )


@pytest.mark.parametrize("kind", ["circular", "rectangular", "elliptical"])
def test_wall_updates_match_reconstruction_and_are_differentiable(kind):
    """Compare compiled wall updates with reconstructed models and analytic gradients.

    Args:
        kind: Cross-section family name.

    Returns:
        None. Assertions verify the expected numerical values or validation behavior.
    """
    robot = model(link_spec(kind))
    traces = []

    @eqx.filter_jit
    def update(wall):
        """Update the wall profile and rebuild material responses.

        Args:
            wall: Scalar wall thickness in metres.

        Returns:
            Tuple of mass matrices, stiffness, damping, and the mid-link geometry query.
        """
        traces.append(True)
        section = robot.params._pack(robot.structure).link.cross_section
        updated = robot.update_link_params(
            cross_section_coefficients=(
                section.replace(coefficients=section.coefficients.at[0, -1].set(wall))
            ).coefficients
        ).with_isotropic_material(MATERIAL)
        return (
            updated.mass_matrices,
            updated.K,
            updated.D_active,
            updated.cross_section_geometry(jnp.zeros(6), LENGTH / 2),
        )

    update(jnp.array(0.002))
    mass, stiffness, damping, geometry = update(jnp.array(0.003))
    assert len(traces) == 1
    rebuilt = model(link_spec(kind, wall=0.003))
    assert_allclose(mass, rebuilt.mass_matrices)
    assert_allclose(stiffness, rebuilt.K)
    assert_allclose(damping, rebuilt.D_active)
    for actual, expected in zip(
        geometry, rebuilt.cross_section_geometry(jnp.zeros(6), LENGTH / 2), strict=True
    ):
        assert_allclose(actual, expected)
    derivative = jax.grad(lambda t: update(t)[0][0, 0, 3, 3])(jnp.array(0.002))
    expected = DENSITY * (
        2 * np.pi * (0.03 - 0.002)
        if kind == "circular"
        else np.pi * (0.03 + 0.02 - 2 * 0.002)
        if kind == "elliptical"
        else 2 * (0.04 + 0.06 - 4 * 0.002)
    )
    assert_allclose(derivative, expected, rtol=1e-10)


def test_mixed_solid_hollow_families_use_one_geometry_query():
    """Check shared geometry queries for mixed solid and hollow section families.

    Returns:
        None. Assertions verify the expected numerical values or validation behavior.
    """
    robot = model(
        link_spec("circular", wall=None),
        link_spec("rectangular"),
        link_spec("circular"),
        link_spec("elliptical"),
    )
    sections = evaluate_cross_sections(
        robot, jnp.zeros(robot.num_coordinates), LENGTH * np.array([0.5, 1.5, 2.5, 3.5])
    )
    assert [s.inner_dimensions is not None for s in sections] == [
        False,
        True,
        True,
        True,
    ]
    assert [s.geometry for s in sections] == [0, 1, 0, 2]


@pytest.mark.parametrize("kind", ["circular", "rectangular", "elliptical"])
def test_axial_dynamics_use_material_area_after_wall_update(kind):
    """Verify that axial dynamics use the updated hollow material area.

    Args:
        kind: Cross-section family name.

    Returns:
        None. Assertions verify the expected numerical values or validation behavior.
    """
    robot = model(link_spec(kind))
    section = robot.params._pack(robot.structure).link.cross_section
    robot = robot.update_link_params(
        cross_section_coefficients=(
            section.replace(coefficients=section.coefficients.at[0, -1].set(0.003))
        ).coefficients
    ).with_isotropic_material(MATERIAL)
    solid = model(link_spec(kind, wall=None))
    q = jnp.zeros(6)
    _, outer, _ = robot.cross_section_geometry(q, LENGTH / 2)
    area = expected_properties(kind, np.asarray(outer), 0.003)[0]
    solid_area = {
        "circular": np.pi * 0.03**2,
        "rectangular": 0.04 * 0.06,
        "elliptical": np.pi * 0.03 * 0.02,
    }[kind]
    mass, _, gravity = robot.dynamics_terms(q, q, backend="jax")
    solid_mass, _, solid_gravity = solid.dynamics_terms(q, q, backend="jax")
    # Uniform axial strain gives each material point velocity proportional to s.
    assert_allclose(mass[3, 3], DENSITY * area * LENGTH**3 / 3, rtol=1e-10)
    assert_allclose(mass[3, 3] / solid_mass[3, 3], area / solid_area)
    # Gravity acts only on translational mass, so all generalized loads scale by A.
    assert_allclose(gravity, solid_gravity * area / solid_area, atol=1e-12)


@pytest.mark.parametrize(
    "kind,wall",
    [
        ("circular", 0.03),
        ("rectangular", 0.02),
        ("circular", -0.001),
        ("rectangular", 0.0),
        ("elliptical", 0.02),
        ("elliptical", -0.001),
    ],
)
def test_invalid_cavities_are_rejected_at_construction(kind, wall):
    """Reject cavity dimensions outside the construction domain.

    Args:
        kind: Cross-section family name.
        wall: Invalid wall thickness in metres.

    Returns:
        None. Assertions verify the expected numerical values or validation behavior.
    """
    with pytest.raises(ValueError):
        link_spec(kind, wall=wall)


@pytest.mark.parametrize(
    "kind,wall", [("circular", 0.025), ("rectangular", 0.016), ("elliptical", 0.016)]
)
def test_tapered_cavity_must_fit_at_tip_on_construction_and_update(kind, wall):
    """Validate tapered cavity bounds at the link tip.

    Args:
        kind: Cross-section family name.
        wall: Wall thickness that closes or exceeds the tip cavity, in metres.

    Returns:
        None. Assertions verify the expected numerical values or validation behavior.
    """
    with pytest.raises(ValueError, match="positive cavity"):
        link_spec(kind, wall=wall, tapered=True)
    robot = model(link_spec(kind, tapered=True))
    section = robot.params._pack(robot.structure).link.cross_section
    with pytest.raises(ValueError, match="positive cavity"):
        robot.update_link_params(
            cross_section_coefficients=(
                section.replace(coefficients=section.coefficients.at[0, -1].set(wall))
            ).coefficients
        )


@pytest.mark.parametrize("cls", [PCS, PlanarPCS])
def test_solid_only_systems_reject_hollow_link_specs(cls):
    with pytest.raises(ValueError, match="require GVS"):
        cls.from_links([link_spec("circular")])


def test_geometry_updates_preserve_explicit_constitutive_and_inertia_overrides():
    robot = model(link_spec("rectangular"))
    custom_inertia = jnp.eye(6)[None]
    robot = robot.update_link_params(sectional_inertia=custom_inertia)
    section = robot.params._pack(robot.structure).link.cross_section
    updated = robot.update_link_params(
        cross_section_coefficients=(
            section.replace(coefficients=section.coefficients.at[0, -1].set(0.003))
        ).coefficients
    )
    assert_allclose(updated.K, robot.K)
    assert_allclose(updated.D_active, robot.D_active)
    assert not np.allclose(updated.mass_matrices, robot.mass_matrices)
    assert_allclose(
        sectional_inertias(
            updated.params._pack(updated.structure).link, updated.inner_mass_matrices
        ),
        np.broadcast_to(custom_inertia[:, None], updated.inner_mass_matrices.shape),
    )


@pytest.mark.parametrize(
    "geometry,dimensions,expected",
    [
        (CrossSectionGeometry.RECTANGULAR, [1.0, 1.0], 7 / 48),
        (CrossSectionGeometry.ELLIPTICAL, [2.0, 1.0], 8 * np.pi / 5),
    ],
)
def test_non_circular_torsion_is_distinct_from_polar_mass_moment(
    geometry, dimensions, expected
):
    assert not np.isclose(
        expected, section_properties(geometry, jnp.array(dimensions))[0]
    )
    kind = (
        "rectangular" if geometry == CrossSectionGeometry.RECTANGULAR else "elliptical"
    )
    robot = model(
        replace(
            link_spec(kind, wall=None),
            cross_section_coefficients=tuple(dimensions),
            constitutive_law=RodConstitutiveLaw(torsion=TorsionRodModel.SAINT_VENANT),
        )
    )
    assert_allclose(robot.K[0, 0], LENGTH * SHEAR * expected, rtol=1e-8)
    assert_allclose(robot.D_active[0, 0], LENGTH * DAMPING * expected, rtol=1e-8)
    assert_allclose(
        robot.mass_matrices[0, 0, 0, 0],
        DENSITY * section_properties(geometry, jnp.array(dimensions))[0],
    )


@pytest.mark.skipif(
    jax.default_backend() != "gpu", reason="Warp dynamics requires a GPU"
)
def test_hollow_link_dynamics_match_warp_after_wall_update():
    robot = model(link_spec("rectangular"))
    section = robot.params._pack(robot.structure).link.cross_section
    robot = robot.update_link_params(
        cross_section_coefficients=(
            section.replace(coefficients=section.coefficients.at[0, -1].set(0.003))
        ).coefficients
    ).with_isotropic_material(MATERIAL)
    q = jnp.array([0.1, -0.2, 0.3, 0.01, 0.02, -0.01])
    for actual, expected in zip(
        robot.dynamics_terms(q, 0.1 * q, backend="warp"),
        robot.dynamics_terms(q, 0.1 * q, backend="jax"),
        strict=True,
    ):
        assert_allclose(actual, expected, rtol=2e-8, atol=2e-11)


def explicit_ellipse(
    *, inner_semiaxes=(0.018, 0.009), tapered=False, wall_thickness=None
):
    """Build an explicitly parameterized cavity for shared geometry tests.

    Args:
        inner_semiaxes: Cavity axes along material y/z in metres, each constant or
            linear.
        tapered: Whether outer dimensions vary linearly along the link.
        wall_thickness: Optional competing wall input used to test ambiguity rejection.

    Returns:
        An elliptical LinkSpec using the shared material and constitutive law.
    """
    return LinkSpec.elliptical(
        length=LENGTH,
        density=DENSITY,
        semi_major=LinearProfile(0.03, 0.025) if tapered else 0.03,
        semi_minor=LinearProfile(0.02, 0.015) if tapered else 0.02,
        inner_semiaxes=inner_semiaxes,
        wall_thickness=wall_thickness,
        young_modulus=YOUNG,
        shear_modulus=SHEAR,
        material_damping_coefficient=DAMPING,
        reference_strain=[0, 0, 0, 1, 0, 0],
        constitutive_law=RodConstitutiveLaw(
            TransverseShearRodModel.EFFECTIVE_AREA, TorsionRodModel.SAINT_VENANT
        ),
    )


@pytest.mark.parametrize("tapered", [False, True])
def test_explicit_ellipse_matches_wall_convenience(tapered):
    """Compare equivalent explicit-axis and wall-offset models.

    Args:
        tapered: Whether both models use linear profiles.

    Returns:
        None. Assertions verify the expected numerical values or validation behavior.
    """
    inner = (
        (LinearProfile(0.028, 0.023), LinearProfile(0.018, 0.013))
        if tapered
        else (0.028, 0.018)
    )
    direct = model(explicit_ellipse(inner_semiaxes=inner, tapered=tapered))
    wall = model(link_spec("elliptical", wall=0.002, tapered=tapered))
    assert_allclose(direct.mass_matrices, wall.mass_matrices, rtol=1e-12)
    assert_allclose(direct.K, wall.K, rtol=2e-10, atol=1e-12)
    assert_allclose(direct.D_active, wall.D_active, rtol=2e-10, atol=1e-12)
    sections = evaluate_cross_sections(
        direct, jnp.zeros(6), jnp.array([0.0, LENGTH / 2, LENGTH])
    )
    for index, section in enumerate(sections):
        expected = np.array([0.028, 0.018]) - (index / 2 * 0.005 if tapered else 0)
        assert_allclose(section.inner_dimensions, expected)
        assert section.contours(24).shape == (2, 24, 3)


@pytest.mark.parametrize(
    "inner",
    [
        (0.0, 0.0),
        (0.0, 0.01),
        (-0.01, 0.01),
        (0.03, 0.01),
        (0.01, 0.02),
        (0.04, 0.01),
        (0.01,),
        (0.01, 0.01, 0.01),
        (0.01, float("nan")),
    ],
)
def test_explicit_ellipse_rejects_invalid_cavities(inner):
    """Reject malformed, nonfinite, or non-nested inner semiaxes.

    Args:
        inner: Invalid inner-axis input supplied to the link factory.

    Returns:
        None. Assertions verify the expected numerical values or validation behavior.
    """
    with pytest.raises(ValueError):
        explicit_ellipse(inner_semiaxes=inner)


def test_explicit_ellipse_rejects_ambiguous_input_and_invalid_tip():
    """Reject competing cavity inputs and tapered cavities outside the tip boundary.

    Returns:
        None. Assertions verify the expected numerical values or validation behavior.
    """
    with pytest.raises(ValueError, match="not both"):
        explicit_ellipse(wall_thickness=0.001)
    with pytest.raises(ValueError, match="strictly inside"):
        explicit_ellipse(
            inner_semiaxes=(LinearProfile(0.018, 0.026), 0.009), tapered=True
        )


def test_explicit_ellipse_updates_and_inner_axis_derivatives():
    """Check inner-axis update validation and analytic material-area derivatives.

    Returns:
        None. Assertions verify the expected numerical values or validation behavior.
    """
    robot = model(explicit_ellipse())
    coeff = robot.params._pack(robot.structure).link.cross_section.coefficients

    def area(inner):
        """Recover material area from an updated translational mass entry.

        Args:
            inner: Inner semiaxes along material y/z, shape (2,), in metres.

        Returns:
            Scalar material area in square metres.
        """
        updated = robot.update_link_params(
            cross_section_coefficients=coeff.at[0, 2:].set(inner)
        )
        return updated.mass_matrices[0, 0, 3, 3] / DENSITY

    assert_allclose(
        jax.grad(area)(jnp.array([0.018, 0.009])),
        -np.pi * np.array([0.009, 0.018]),
        rtol=1e-10,
    )
    with pytest.raises(ValueError, match="strictly inside"):
        robot.update_link_params(cross_section_coefficients=coeff.at[0, 2].set(0.031))


def _shear_model(*links):
    """Use unequal quadrature orders to exercise padding in material integration."""
    return GVS.from_segments(
        [
            GVSSegment(
                joint=JointSpec.fixed(),
                link=link,
                strain_parameterization=SigmoidStrainParameterization(
                    strain_components=("sigma_y",)
                ),
                num_gauss_points=5 + i,
            )
            for i, link in enumerate(links)
        ],
        backend="jax",
    )


def test_material_quadrature_reuses_sections_across_configurations(monkeypatch):
    """State evaluation must reuse the prepared physical matrices."""
    from soromox.systems.gvs import _constitutive, _material

    robot = _shear_model(
        *(
            link_spec(kind, tapered=True)
            for kind in ("circular", "rectangular", "elliptical")
        )
    )
    for i, segment in enumerate(robot.params.segments):
        layout = robot.structure.segments[i]
        n = layout.num_gauss_points
        points = robot.integration_points[i, 1 : n + 1]
        expected = _material.sectional_operators(segment.link, layout.link, points)
        for actual, ref in zip(
            (robot.sectional_elastic[i], robot.sectional_viscous[i]),
            expected,
            strict=True,
        ):
            assert actual.shape[-2:] == (6, 1)
            assert_allclose(actual[:n] * np.eye(6), ref, rtol=1e-11, atol=1e-13)
            assert_allclose(actual[n:], 0.0)

    def forbidden(*args, **kwargs):
        raise AssertionError("State evaluation recomputed sectional properties")

    monkeypatch.setattr(_material, "sectional_material_operators", forbidden)

    def response(q, kind):
        return _constitutive._material_response_jax(robot, q, kind=kind)

    for center in (0.25, 0.6):
        q = jnp.tile(jnp.array([0.1, 4.0, center]), 3)
        v = q * 0.01
        force = response(q, "force")
        damping = response(q, "damping")
        assert_allclose(force, jax.grad(lambda x: response(x, "energy"))(q), rtol=1e-11)
        dq, dv = _constitutive.force_jacobians(robot, q, v)
        assert_allclose(dv, damping, atol=1e-12)
        expected = jax.jacfwd(
            lambda x, v=v: _constitutive._material_response_jax(
                robot, x, kind="passive", v=v
            )
        )(q)
        assert_allclose(dq, expected, rtol=1e-11, atol=1e-12)


def test_material_quadrature_tracks_geometry_and_material_gradients():
    """Updating a cavity and modulus refreshes the force and its derivatives."""
    robot = _shear_model(explicit_ellipse(tapered=True))
    link = robot.params.segments[0].link
    q = jnp.array([0.1, 4.0, 0.4])

    def force(scales):
        coeff = link.cross_section_coefficients.at[-1].multiply(scales[0])
        material = link.material.replace(
            young_modulus=link.material.young_modulus * scales[1]
        )
        updated = robot.update_link_params(
            cross_section_coefficients=[coeff], material=[material]
        )
        return updated._elastic_force(q)[0]

    x = jnp.ones(2)
    assert_allclose(force(x), robot._elastic_force(q)[0], rtol=1e-12)
    derivative = jax.jit(jax.grad(force))(x)
    for i, direction in enumerate(jnp.eye(2)):
        h = 1e-5
        finite = (force(x + h * direction) - force(x - h * direction)) / (2 * h)
        assert abs(finite) > 1e-7
        assert_allclose(derivative[i], finite, rtol=1e-6, atol=1e-10)


def test_parallel_section_update_preserves_mixed_orders_and_gradients(monkeypatch):
    """Exercise both CPU halves, a partial spline block, and a short solid link."""
    from soromox.systems.gvs import _material

    with jax.default_device(jax.devices("cpu")[0]):
        robot = GVS.from_segments(
            [
                GVSSegment(
                    joint=JointSpec.fixed(),
                    link=link_spec(kind, tapered=True, wall=wall),
                    strain_parameterization=SigmoidStrainParameterization(
                        strain_components=("sigma_y",)
                    ),
                    num_gauss_points=n,
                )
                for kind, wall, n in (
                    ("circular", None, 7),
                    ("elliptical", 0.002, 4097),
                )
            ],
            backend="jax",
        )
        short, long = robot.params.segments
        link = long.link

        def design(scale):
            coefficients = link.cross_section_coefficients.at[-1].multiply(scale)
            material = link.material.replace(
                young_modulus=link.material.young_modulus * scale
            )
            changed = link.replace(
                cross_section_coefficients=coefficients, material=material
            )
            return robot.params.replace(segments=(short, long.replace(link=changed)))

        monkeypatch.setattr(_material, "_cpu_count", lambda: 1)
        assert not _material.section_groups(robot.structure, robot.integration_points)
        monkeypatch.setattr(_material, "_cpu_count", lambda: 2)
        groups = _material.section_groups(robot.structure, robot.integration_points)
        assert set(groups) == {1}
        assert len(groups[1]) == 2
        reference = eqx.filter_jit(lambda p: robot.with_params(p))
        update = robot.make_parameter_updater()
        submitted = []
        submit = _material._section_pool.submit

        def record(*args):
            submitted.append(True)
            return submit(*args)

        monkeypatch.setattr(_material._section_pool, "submit", record)
        for scale in (1.01, 0.99):
            params = design(scale)
            actual = update(params)
            expected = reference(params)
            for a, b in zip(
                jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True
            ):
                assert_allclose(a, b, rtol=2e-12, atol=1e-13)
            assert_allclose(actual.sectional_elastic[0, 7:], 0.0)
        eager = robot.with_params(params)
        assert_allclose(eager.sectional_elastic, actual.sectional_elastic, rtol=2e-12)
        assert len(submitted) == 3

        def objective(scale):
            return jnp.sum(update(design(scale)).sectional_elastic[1, :, 4, 0])

        h = 1e-5
        finite = (objective(1.0 + h) - objective(1.0 - h)) / (2 * h)

        def forbidden(*args, **kwargs):
            raise AssertionError("A traced update dispatched work to a CPU thread")

        monkeypatch.setattr(_material._section_pool, "submit", forbidden)
        derivative = jax.jit(jax.grad(objective))(1.0)
        assert abs(finite) > 1.0
        assert_allclose(derivative, finite, rtol=2e-7)
