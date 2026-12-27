"""Check model identity, traversal and spatial coordinate order."""

import numpy as np
import pytest

import soromox.model as smx
from tests.cases.mechanisms import compliant_arm, hinged_rod

_BEND = ("kappa_z",)


def test_build_three_models_from_one_hinged_rod() -> None:
    """Resolve the one, five and six coordinate versions of the same mechanism."""
    spec = hinged_rod()
    proximal, distal = spec.links
    rigid = spec.build(spatial_discretization=smx.GVS.rigid())
    assert rigid.num_generalized_coordinates == rigid.num_generalized_velocities == 1
    root, tip = rigid.link_layouts
    assert root.q == rigid.joint_layouts[0].q == slice(0, 0)
    assert rigid.joint_layouts[1].q == slice(0, 1)
    assert tip.q == slice(1, 1)
    assert root.spatial_discretization.basis is None
    assert root.quadrature.boundaries == (0, 1)
    assert len(root.quadrature.fractions) == 5

    choices = {
        distal: smx.GVS.legendre(order=1, strain_components=_BEND),
        proximal: smx.GVS.legendre(order=0, cells=2, strain_components=_BEND),
    }
    mixed = spec.build(spatial_discretization=choices)
    assert mixed.num_generalized_coordinates == mixed.num_generalized_velocities == 5
    root, tip = mixed.link_layouts
    assert root.q == root.v == slice(0, 2)
    hinge = mixed.joint_layouts[1]
    assert hinge.q == hinge.v == slice(2, 3)
    assert tip.q == tip.v == slice(3, 5)
    assert hinge.joint is spec.joints[1]
    assert tip.parent_index == 0
    assert root.parent_index is None

    choices[proximal] = smx.GVS.legendre(order=1, strain_components=_BEND)
    choices[distal] = smx.GVS.legendre(order=2, strain_components=_BEND)
    higher = spec.build(spatial_discretization=choices)
    assert higher.num_generalized_coordinates == higher.num_generalized_velocities == 6
    assert higher.link_layouts[1].q == slice(3, 6)
    assert root.spatial_discretization.cells == 2
    assert higher is not spec.build(spatial_discretization=choices)
    for model in (rigid, mixed, higher):
        assert model.spec is spec
        assert tuple(layout.link for layout in model.link_layouts) == spec.links


def test_shared_basis_and_coefficient_order() -> None:
    """Group coefficients by cell and component with degree varying fastest."""
    assert smx.GVS.legendre(order=0).coefficient_shape == (1, 6, 1)
    assert smx.GVS.rigid().num_coordinates == 0
    components = ["kappa_y", "kappa_z", "sigma_x"]
    choice = smx.GVS.legendre(order=1, cells=2, strain_components=components)
    components.clear()
    assert choice.basis.strain_components == ("kappa_y", "kappa_z", "sigma_x")
    model = hinged_rod().build(spatial_discretization=choice)
    assert model.num_generalized_coordinates == model.num_generalized_velocities == 25
    assert choice.coefficient_shape == (2, 3, 2)
    q = np.arange(model.num_generalized_coordinates)
    for layout, start in zip(model.link_layouts, (0, 13), strict=True):
        coefficients = q[layout.q].reshape(choice.coefficient_shape)
        np.testing.assert_array_equal(coefficients[1, 1], [start + 8, start + 9])


@pytest.mark.parametrize(
    ("mount", "num_coordinates", "num_dofs"),
    [
        (smx.JointSpec.fixed(), 0, 0),
        (smx.JointSpec.planar(), 3, 3),
        (smx.JointSpec.free(), 7, 6),
    ],
)
def test_root_and_compound_widths(
    mount: smx.JointSpec, num_coordinates: int, num_dofs: int
) -> None:
    """Track the quaternion offset through strain and scalar joint blocks.

    Args:
        mount: Joint connecting the first link to the world.
        num_coordinates: Stored coordinates contributed by this joint.
        num_dofs: Generalized velocities contributed by this joint.
    """
    root, child = hinged_rod().links
    yaw = smx.JointSpec.revolute("yaw", axis=(0, 0, 1))
    slide = smx.JointSpec.prismatic("slide", axis=(0, 1, 0))
    wrist = smx.JointSpec.compound("wrist", motions=(yaw, slide))
    spec = smx.ModelSpec(root, root_joint=mount).attach(
        child, parent=root.tip, joint=wrist
    )
    model = spec.build(
        spatial_discretization=smx.GVS.legendre(order=0, strain_components=_BEND)
    )
    first = model.link_layouts[0]
    base, wrist_layout = model.joint_layouts
    assert base.q == slice(0, num_coordinates)
    assert base.v == slice(0, num_dofs)
    assert first.q == slice(num_coordinates, num_coordinates + 1)
    assert first.v == slice(num_dofs, num_dofs + 1)
    assert wrist_layout.joint.motions == (yaw, slide)
    assert wrist_layout.q == slice(num_coordinates + 1, num_coordinates + 3)
    assert wrist_layout.v == slice(num_dofs + 1, num_dofs + 3)
    assert (model.num_generalized_coordinates, model.num_generalized_velocities) == (
        num_coordinates + 4,
        num_dofs + 4,
    )


def test_out_of_order_tree_with_welds_and_closure() -> None:
    """Visit parents before children and siblings in attachment order."""
    root, left = hinged_rod().links
    right, tip = hinged_rod().links
    spec = smx.ModelSpec(
        root,
        connections=(
            smx.Connection(left.tip, tip),
            smx.Connection(root.tip, left),
            smx.Connection(root.tip, right),
        ),
    ).constrain("bridge", tip.tip, right.tip, kind="point")
    model = spec.build(
        spatial_discretization=smx.GVS.legendre(order=0, strain_components=_BEND)
    )
    assert model.num_generalized_coordinates == model.num_generalized_velocities == 4
    assert tuple(s.link for s in model.link_layouts) == (root, left, tip, right)
    assert tuple(s.parent_index for s in model.link_layouts) == (None, 0, 1, 0)
    assert tuple(layout.joint for layout in model.joint_layouts) == (
        spec.root_joint,
        spec.connections[1].joint,
        spec.connections[0].joint,
        spec.connections[2].joint,
    )
    for i, joint in enumerate(model.joint_layouts):
        assert joint.q == joint.v == slice(i, i)
    for i, link in enumerate(model.link_layouts):
        assert link.q == link.v == slice(i, i + 1)


def test_prescribed_bodies_and_rod_in_one_model() -> None:
    """Skip prescribed bodies when applying a shared strain basis."""
    arm = compliant_arm()
    model = arm.build()
    assert model.num_generalized_coordinates == model.num_generalized_velocities == 2
    assert all(
        s.spatial_discretization is None and s.quadrature is None
        for s in model.link_layouts
    )
    rod = hinged_rod().root
    mixed = arm.attach(rod, parent=arm.links[1].tip)
    choice = smx.GVS.legendre(order=0)
    shared = mixed.build(spatial_discretization=choice)
    assert shared.num_generalized_coordinates == shared.num_generalized_velocities == 8
    assert (
        shared.link_layouts
        == mixed.build(spatial_discretization={rod: choice}).link_layouts
    )
    with pytest.raises(ValueError, match="rod in this model"):
        mixed.build(spatial_discretization={rod: choice, arm.root: choice})
