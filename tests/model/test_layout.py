"""Check model identity, traversal and spatial coordinate order."""

from dataclasses import replace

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
    assert rigid.nq == rigid.nv == 1
    root, tip = rigid.link_layouts
    assert root.q == rigid.joint_layouts[0].q == slice(0, 0)
    assert rigid.joint_layouts[1].q == slice(0, 1)
    assert tip.q == slice(1, 1)
    assert root.discretization.basis is None
    assert root.quadrature.boundaries == (0, 1)
    assert len(root.quadrature.fractions) == 5

    choices = {
        distal: smx.GVS.legendre(order=1, strain_components=_BEND),
        proximal: smx.GVS.legendre(order=0, cells=2, strain_components=_BEND),
    }
    mixed = spec.build(spatial_discretization=choices)
    assert mixed.nq == mixed.nv == 5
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
    assert higher.nq == higher.nv == 6
    assert higher.link_layouts[1].q == slice(3, 6)
    assert root.discretization.cells == 2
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
    assert model.nq == model.nv == 25
    assert choice.coefficient_shape == (2, 3, 2)
    q = np.arange(model.nq)
    for layout, start in zip(model.link_layouts, (0, 13), strict=True):
        coefficients = q[layout.q].reshape(choice.coefficient_shape)
        np.testing.assert_array_equal(coefficients[1, 1], [start + 8, start + 9])


@pytest.mark.parametrize(
    ("mount", "nq", "nv"),
    [
        (smx.JointSpec.fixed(), 0, 0),
        (smx.JointSpec.planar(), 3, 3),
        (smx.JointSpec.free(), 7, 6),
    ],
)
def test_root_and_compound_widths(mount: smx.JointSpec, nq: int, nv: int) -> None:
    """Track the quaternion offset through strain and scalar joint blocks."""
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
    assert base.q == slice(0, nq)
    assert base.v == slice(0, nv)
    assert first.q == slice(nq, nq + 1)
    assert first.v == slice(nv, nv + 1)
    assert wrist_layout.joint.motions == (yaw, slide)
    assert wrist_layout.q == slice(nq + 1, nq + 3)
    assert wrist_layout.v == slice(nv + 1, nv + 3)
    assert (model.nq, model.nv) == (nq + 4, nv + 4)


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
    assert model.nq == model.nv == 4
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
    assert model.nq == model.nv == 2
    assert all(
        s.discretization is None and s.quadrature is None for s in model.link_layouts
    )
    rod = hinged_rod().root
    mixed = arm.attach(rod, parent=arm.links[1].tip)
    choice = smx.GVS.legendre(order=0)
    shared = mixed.build(spatial_discretization=choice)
    assert shared.nq == shared.nv == 8
    assert (
        shared.link_layouts
        == mixed.build(spatial_discretization={rod: choice}).link_layouts
    )
    with pytest.raises(ValueError, match="rod in this model"):
        mixed.build(spatial_discretization={rod: choice, arm.root: choice})


def test_plane_is_local_and_explicit() -> None:
    """Constrain local strain support independently of the world mount."""
    spatial = hinged_rod().root
    planar = smx.LinkSpec(
        "planar",
        length=spatial.length,
        density=spatial.density,
        material=spatial.material,
        cross_section=spatial.cross_section,
        strain_plane="xy",
    )
    spec = smx.ModelSpec(planar, root_joint=smx.JointSpec.free())
    choice = smx.GVS.legendre(
        order=0, strain_components=("kappa_z", "sigma_x", "sigma_y")
    )
    model = spec.build(spatial_discretization=choice)
    assert (model.nq, model.nv) == (10, 9)
    for component in ("kappa_x", "kappa_y", "sigma_z"):
        with pytest.raises(ValueError, match="strain_plane"):
            spec.build(
                spatial_discretization=smx.GVS.legendre(
                    order=0, strain_components=(component,)
                )
            )
    full = smx.GVS.legendre(order=0)
    assert (
        replace(spec, root=spatial, root_joint=smx.JointSpec.planar())
        .build(spatial_discretization=full)
        .nv
        == 9
    )


def test_require_exact_link_coverage() -> None:
    """Reject missing, foreign and mistyped entries before allocating state."""
    spec = hinged_rod()
    rigid = smx.GVS.rigid()
    for incomplete in (None, {}, {spec.root: rigid}):
        with pytest.raises(ValueError, match="distal"):
            spec.build(spatial_discretization=incomplete)
    with pytest.raises(ValueError, match="rod in this model"):
        spec.build(
            spatial_discretization={spec.root: rigid, hinged_rod().links[1]: rigid}
        )
    with pytest.raises(TypeError, match="GVS"):
        spec.build(spatial_discretization={spec.root: None})
    with pytest.raises(TypeError, match="GVS"):
        spec.build(spatial_discretization=[rigid])


@pytest.mark.parametrize(
    "components", [(), ("kappa_z", "kappa_z"), ("twist",), ("sigma_y", "kappa_z")]
)
def test_reject_invalid_components(components: tuple[str, ...]) -> None:
    """Require a nonempty ordered subset of canonical strain components."""
    with pytest.raises(ValueError, match="strain_components"):
        smx.GVS.legendre(order=0, strain_components=components)


def test_invalid_basis_and_partition() -> None:
    """Reject invalid orders, cell counts and unsupported spatial descriptions."""
    for value in (-1, True, 0.5):
        with pytest.raises(ValueError, match="order"):
            smx.GVS.legendre(order=value)
    for value in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="cells"):
            smx.GVS.legendre(order=0, cells=value)
    with pytest.raises(ValueError, match="rigid"):
        smx.GVS(basis=None, cells=2)
    with pytest.raises(TypeError, match="LegendreBasis"):
        smx.GVS(basis="linear")
    with pytest.raises(TypeError, match="quadrature"):
        smx.GVS.rigid(quadrature=5)
