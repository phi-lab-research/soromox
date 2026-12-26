"""Check mechanical field offsets and query dimensions without a backend."""

from types import SimpleNamespace

import numpy as np

from soromox import DynamicsTerms
from soromox import model as sm
from soromox.execution import defaults
from soromox.execution.mechanics import layout, output_shape, serial
from tests.cases.mechanisms import compliant_arm, filtered_flexor


def test_physical_columns() -> None:
    """Match offsets to the actual scalar widths of the default parameter leaves."""
    arm = compliant_arm().build()
    rod = filtered_flexor().build(spatial_discretization=sm.GVS.legendre(order=0))
    run = SimpleNamespace(groups=(arm, rod), _ops=SimpleNamespace(array=lambda _, x: x))
    params = defaults.parameters(run)
    for model in (arm, rod):
        offsets = {}
        width = 0
        for key in layout.fields(model):
            offsets[key[1:]] = width
            width += np.size(params._leaves[key])
        if model is rod:
            assert offsets[rod.spec.root, "length"] == layout.LENGTH
            assert (
                offsets[rod.spec.root, "cross_section_height"]
                == layout.CROSS_SECTION_HEIGHT
            )
            assert (
                offsets[rod.spec.root, "cross_section_width"]
                == layout.CROSS_SECTION_WIDTH
            )
            assert (
                offsets[rod.spec.root, "cross_section_angle"]
                == layout.CROSS_SECTION_ANGLE
            )
            assert offsets[rod.spec.root, "reference_strain"] == layout.REFERENCE_STRAIN
            start = layout.ROD_END
        else:
            for joint, base in zip(
                arm.spec.joints, (layout.FIRST_JOINT, layout.SECOND_JOINT), strict=True
            ):
                assert offsets[joint, "axis"] == base + layout.AXIS
                assert offsets[joint, "armature"] == base + layout.ARMATURE
            start = layout.JOINTS_END
        for body, _ in layout.bodies(model):
            assert offsets[body, "mass"] == start + layout.MASS
            assert offsets[body, "com"] == start + layout.COM
            assert offsets[body, "inertia_com"] == start + layout.INERTIA_COM
            start += layout.BODY_WIDTH
        assert width == start


def test_output_shapes() -> None:
    """Preserve local world, sample and velocity axes in all result descriptions."""
    assert output_shape("forward_kinematics", 3, 2) == (3, 4, 4)
    assert output_shape("jacobian", 3, 2, (5,)) == (3, 5, 6, 2)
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
        path = serial.kinematics(model, 2, spec.root.tip)
        assert len(path.components) == width
        assert path.steps[-1, serial.STOP] == width
        assert path.steps[-1, serial.KIND] == serial.BACKBONE
