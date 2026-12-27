"""Check mechanical field offsets and query dimensions without a backend."""

from types import SimpleNamespace

import numpy as np
import pytest

from soromox import DynamicsTerms
from soromox import model as sm
from soromox.execution import defaults
from soromox.execution.mechanics import layout, output_shape, traversal
from soromox.execution.mechanics.strain import strain_map
from soromox.execution.queries import UnsupportedQueryError
from tests.cases.mechanisms import (
    bending_rod,
    compliant_arm,
    filtered_flexor,
    serial_model,
)


def test_physical_columns() -> None:
    """Match offsets to the actual scalar widths of the default parameter leaves."""
    arm = compliant_arm().build()
    rod = filtered_flexor().build(spatial_discretization=sm.GVS.legendre(order=0))
    models = (arm, rod, serial_model())
    runtime = SimpleNamespace(groups=models, _ops=SimpleNamespace(array=lambda _, x: x))
    params = defaults.parameters(runtime)
    for model in models:
        dynamics = layout.dynamics(model, 2)
        offsets = {}
        width = 0
        for key in dynamics.path.fields:
            offsets[key[1:]] = width
            width += np.size(params._leaves[key])
        assert width == dynamics.path.width
        for index, axis, field in dynamics.joints:
            joint = next(
                item.joint
                for item in model.joint_layouts
                if item.v.start == index and item.v.stop > index
            )
            assert offsets[joint, "axis"] == axis
            assert offsets[joint, "armature"] == field + layout.ARMATURE
        for site in dynamics.sites:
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
        assert len(path.components) == width
        assert path.steps[-1, traversal.STOP] == width
        assert path.steps[-1, traversal.KIND] == traversal.BACKBONE


def test_planar_motion_and_inertia_eligibility() -> None:
    """Retain planar link motion when a rolling base requires spatial inertia."""
    for rolling in (False, True):
        for plane in ("xy", None):
            plan = layout.dynamics(bending_rod(rolling=rolling, plane=plane), 2)
            steps = plan.path.steps
            backbone = steps[:, traversal.KIND] == traversal.BACKBONE
            assert backbone.any()
            np.testing.assert_array_equal(
                steps[:, traversal.IS_PLANAR], backbone & (plane == "xy")
            )
            assert len(plan.planar_link_offsets) == int(plane == "xy")
            assert plan.supports_planar_inertia == (plane == "xy" and not rolling)


def test_custom_strain_sampling() -> None:
    """Sample an independent family and reject an unsupported motion traversal."""

    class SineBasis(sm.StrainBasis):
        """Provide one sinusoidal mode per active component."""

        @property
        def num_modes(self) -> int:
            """Count available modes.

            Returns:
                One sine mode.
            """
            return 1

        def sample(self, coordinates: np.ndarray) -> np.ndarray:
            """Evaluate the sine mode.

            Args:
                coordinates: Local material coordinates.

            Returns:
                One value per grid point with a trailing mode axis.
            """
            return np.sin(coordinates[..., None])

    rod = filtered_flexor().with_actuators()
    basis = SineBasis(order=1, strain_components=("kappa_z",))
    model = rod.build(spatial_discretization=sm.GVS(basis=basis))
    target = rod.root.frame(fraction=((0.0, 0.5, 1.0),))
    sampled = strain_map(model, target, 1)
    np.testing.assert_allclose(sampled.basis[0, :, 2, 0], np.sin([-1.0, 0.0, 1.0]))
    with pytest.raises(UnsupportedQueryError, match="PolynomialBasis.interpolate"):
        traversal.kinematics(model, 1, target)


def test_legendre_mode_order() -> None:
    """Share untransformed modes and retain unequal component widths."""
    rod = filtered_flexor().with_actuators()
    modes = sm.LegendreBasis(
        order=1, strain_components=("kappa_z", "sigma_x"), mode_counts=(1, 2)
    )
    model = rod.build(spatial_discretization=sm.GVS(basis=modes))
    path = traversal.kinematics(model, 1, rod.root.tip)
    np.testing.assert_array_equal(path.modes, [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    full = rod.build(
        spatial_discretization=sm.GVS.legendre(
            order=1, strain_components=("kappa_z", "sigma_x")
        )
    )
    assert traversal.kinematics(full, 1, rod.root.tip).modes.size == 0
