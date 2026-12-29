"""Check mechanical field offsets and query dimensions without a backend."""

from types import SimpleNamespace

import numpy as np

from soromox import DynamicsTerms
from soromox import model as sm
from soromox.execution import defaults
from soromox.execution.mechanics import layout, output_shape, traversal
from tests.cases.mechanisms import (
    CosineBasis,
    bending_rod,
    compliant_arm,
    filtered_flexor,
    mixed_rod_tree,
    serial_model,
    uniform_rod,
)
from tests.execution.integration_cases import coupled_tree


def test_physical_columns() -> None:
    """Match offsets to the actual scalar widths of the default parameter leaves."""
    arm = compliant_arm().build()
    rod = filtered_flexor().build(spatial_discretization=sm.GVS.legendre(order=0))
    models = (arm, rod, serial_model())
    runtime = SimpleNamespace(groups=models, _ops=SimpleNamespace(array=lambda _, x: x))
    params = defaults.parameters(runtime)
    for model in models:
        dynamics_layout = layout.build_dynamics_layout(model, 2)
        offsets = {}
        width = 0
        for key in dynamics_layout.motion_traversal.fields:
            offsets[key[1:]] = width
            width += np.size(params._leaves[key])
        assert width == dynamics_layout.motion_traversal.width
        for index, axis, field in dynamics_layout.scalar_joint_offsets:
            joint = next(
                item.joint
                for item in model.joint_layouts
                if item.v.start == index and item.v.stop > index
            )
            assert offsets[joint, "axis"] == axis
            assert offsets[joint, "armature"] == field + layout.ARMATURE
        for site in dynamics_layout.mass_sites:
            field = int(site[layout.FIELD])
            if site[layout.SHAPE] == layout.BODY:
                body = next(
                    owner for (owner, name), start in offsets.items() if start == field
                )
                assert offsets[body, "mass"] == field + layout.MASS
                assert offsets[body, "com"] == field + layout.COM
                assert offsets[body, "inertia_com"] == field + layout.INERTIA_COM
            else:
                link = next(
                    owner for (owner, name), start in offsets.items() if start == field
                )
                assert offsets[link, "length"] == site[layout.LENGTH]
                assert offsets[link, "reference_strain"] == site[layout.LENGTH] + 1
                assert offsets[link, "cross_section_angle"] == field + layout.ANGLE
                if site[layout.SHAPE] == layout.RECTANGLE:
                    assert (
                        offsets[link, "cross_section_height"] == field + layout.HEIGHT
                    )
                    assert offsets[link, "cross_section_width"] == field + layout.WIDTH
                else:
                    assert (
                        offsets[link, "cross_section_radius"] == field + layout.HEIGHT
                    )


def test_output_shapes() -> None:
    """Preserve local world, sample and velocity axes in all result descriptions."""
    assert output_shape("forward_kinematics", 3, 2) == (3, 4, 4)
    assert output_shape("jacobian", 3, 2, (5,)) == (3, 5, 6, 2)
    assert output_shape("strain", 3, 2, (5,)) == (3, 5, 6)
    assert output_shape("stiffness_matrix", 3, 2) == (3, 2, 2)
    assert output_shape("damping_force", 3, 2) == (3, 2)
    assert output_shape("total_energy", 3, 2) == (3,)
    terms = output_shape("dynamics_terms", 3, 2)
    assert terms == DynamicsTerms((3, 2, 2), (3, 2), (3, 2), (3, 2))


def test_serial_coordinate_widths() -> None:
    """Keep rigid reference shapes and variable basis widths in the same layout."""
    spec = filtered_flexor()
    for width in (0, 1, 2, 3, 6, 8):
        choice = (
            sm.GVS.legendre(
                order=width - 1,
                strain_components=("kappa_z",),
                quadrature=sm.GaussLegendre(points=8),
            )
            if width
            else sm.GVS.rigid()
        )
        model = spec.build(spatial_discretization=choice)
        path = traversal.kinematics(model, 2, spec.root.tip)
        assert len(path.strain_basis.components) == width
        assert path.steps[-1, traversal.STOP] == width
        assert path.steps[-1, traversal.KIND] == traversal.BACKBONE


def test_planar_motion_and_inertia_eligibility() -> None:
    """Retain planar link motion when a rolling base requires spatial inertia."""
    for rolling in (False, True):
        for plane in ("xy", None):
            dynamics_layout = layout.build_dynamics_layout(
                bending_rod(rolling=rolling, plane=plane), 2
            )
            steps = dynamics_layout.motion_traversal.steps
            backbone = steps[:, traversal.KIND] == traversal.BACKBONE
            assert backbone.any()
            np.testing.assert_array_equal(
                steps[:, traversal.IS_PLANAR], backbone & (plane == "xy")
            )
            assert len(dynamics_layout.planar_link_offsets) == int(plane == "xy")
            assert dynamics_layout.supports_planar_inertia == (
                plane == "xy" and not rolling
            )


def test_scalar_joint_offsets_and_coordinate_impedance() -> None:
    """Keep scalar joint fields separate from rows for all generalized velocities."""

    model = coupled_tree()
    description = layout.build_dynamics_layout(model, 1)
    offsets = description.scalar_joint_offsets
    np.testing.assert_array_equal(offsets[:, 0], [2, 3])
    impedance = description.coordinate_impedance
    assert impedance.shape == (4, 9)
    np.testing.assert_array_equal(impedance[:2], 0)
    np.testing.assert_array_equal(impedance[:, [1, 2, 5, 6]], 0)
    assert impedance[2, 4] == impedance[3, 3] != 0


def test_mass_site_layout() -> None:
    """Keep the rigid aggregate and attachment separate from material rows."""
    model = mixed_rod_tree()
    description = layout.build_dynamics_layout(model, 2)
    sites = description.site_layout
    ((first, stop),) = sites.rigid_site_ranges
    attachment = len(description.mass_sites) - 1
    assert 0 < first < stop - 1 < attachment - 1
    assert description.mass_sites[attachment, layout.SHAPE] == layout.BODY
    active = np.r_[0 : first + 1, stop : attachment + 1]
    np.testing.assert_array_equal(sites.active_site_indices, active)
    np.testing.assert_array_equal(
        sites.material_site_indices, np.r_[0:first, stop:attachment]
    )
    np.testing.assert_array_equal(
        description.mass_traversal.targets, description.motion_traversal.targets[active]
    )


def test_impedance_across_bases() -> None:
    """Scatter a spring between two branches without loading the floating base."""
    trunk = uniform_rod("trunk", 0.2)
    left = uniform_rod("left", 0.12)
    right = uniform_rod("right", 0.15)
    spec = sm.ModelSpec(trunk, root_joint=sm.JointSpec.free())
    spec = spec.attach(left, parent=trunk.tip).attach(right, parent=trunk.tip)
    brace = sm.CoordinateImpedance(
        "brace",
        coordinates=(
            right.strain_coordinate(component="sigma_x"),
            left.strain_coordinate(component="kappa_z", mode=1),
        ),
        rest=(0.2, -0.1),
        stiffness=((3.0, 1.0), (1.0, 2.0)),
        damping=((0.5, 0.1), (0.1, 0.2)),
    )
    model = spec.with_passive_elements(brace).build(
        spatial_discretization={
            trunk: sm.GVS.rigid(),
            left: sm.GVS.legendre(order=1, strain_components=("kappa_z",)),
            right: sm.GVS(basis=CosineBasis(strain_components=("sigma_x",))),
        }
    )
    # Six base rates, two left coefficients, then the right coefficient.
    expected = np.zeros((9, 19))
    expected[7:, 0] = [0.0, 0.5]
    expected[7:, 8:10] = [[2.0, 1.0], [1.0, 3.0]]
    expected[7:, 17:] = [[0.2, 0.1], [0.1, 0.5]]
    np.testing.assert_allclose(
        layout.build_dynamics_layout(model, 1).coordinate_impedance, expected
    )
