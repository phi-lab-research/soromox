"""Check mechanical field offsets and query dimensions without a backend."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from soromox import DynamicsTerms
from soromox import model as sm
from soromox.execution import defaults
from soromox.execution.mechanics import layout, output_shape, traversal
from soromox.execution.mechanics.coordinate_impedance import (
    decompose_coordinate_impedance,
)
from tests.cases.mechanisms import (
    CosineBasis,
    bending_rod,
    compliant_arm,
    filtered_flexor,
    mixed_rod_tree,
    serial_model,
    uniform_rod,
)
from tests.execution.constraint_cases import floating_pin
from tests.execution.integration_cases import coupled_modes, coupled_tree


def test_closure_motion_layout() -> None:
    """Share Magnus intervals up to the final tip increment without adding mass."""
    model = floating_pin()
    physical = layout.build_dynamics_layout(model, 2)
    shared = layout.build_dynamics_layout(model, 2, include_closures=True)
    before, after = physical.motion_traversal, shared.motion_traversal
    np.testing.assert_array_equal(before.targets, after.targets)
    np.testing.assert_array_equal(physical.mass_sites, shared.mass_sites)
    np.testing.assert_array_equal(before.steps, after.steps[: len(before.steps)])
    assert len(after.steps) == len(before.steps) + 1
    assert shared.closure_nodes == {model.spec.root.tip: len(before.steps)}


def test_clipped_closure_paths() -> None:
    """Keep variable endpoints and metric cuts across cells off the mass traversal."""
    beam = uniform_rod("beam", 0.2)
    spec = sm.ModelSpec(beam)
    for name, target in (
        ("metric", beam.frame(s=0.11)),
        ("per_world", beam.frame(fraction=(0.2, 0.7))),
        ("fixed", beam.frame(fraction=0.65)),
    ):
        spec = spec.constrain(name, sm.world_frame, target, kind="point")
    model = spec.build(spatial_discretization=sm.GVS.legendre(order=1, cells=2))
    shared = layout.build_dynamics_layout(model, 2, include_closures=True)
    assert set(shared.closure_nodes) == {beam.frame(fraction=0.65)}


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
    np.testing.assert_array_equal(impedance.pairs, [[2, 2], [2, 3], [3, 2], [3, 3]])
    np.testing.assert_array_equal(impedance.preload[:2], 0)
    np.testing.assert_allclose(impedance.coefficients[1:3], [[-7.3, -0.1]] * 2)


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
    impedance = layout.build_dynamics_layout(model, 1).coordinate_impedance
    np.testing.assert_array_equal(impedance.pairs, [[7, 7], [7, 8], [8, 7], [8, 8]])
    np.testing.assert_allclose(impedance.preload, [0.0] * 8 + [0.5], atol=1e-15)
    np.testing.assert_allclose(
        impedance.coefficients, [[2, 0.2], [1, 0.1], [1, 0.1], [3, 0.5]]
    )


def test_impedance_partition() -> None:
    """Equivalent declarations use the same two responses and sparse local rows."""
    assert decompose_coordinate_impedance(coupled_modes(), 0.01) is None
    link = uniform_rod("rod", 0.25)
    targets = tuple(
        link.strain_coordinate(component="kappa_z", cell=i) for i in range(8)
    )
    stiffness = np.eye(8)
    stiffness[0, 7] = stiffness[7, 0] = -0.5
    rest = np.arange(8) * 0.01

    def build(*groups: list[int]) -> sm.Model:
        """Specify the same matrix as one or more components.

        Args:
            *groups: Coordinate indices for each independent element.

        Returns:
            A rod with one coupled pair and six independent springs.
        """
        elements = tuple(
            sm.CoordinateImpedance(
                str(i),
                coordinates=tuple(targets[j] for j in group),
                rest=rest[group],
                stiffness=stiffness[np.ix_(group, group)],
                damping=0.01 * stiffness[np.ix_(group, group)],
            )
            for i, group in enumerate(groups)
        )
        return sm.ModelSpec(link, passive_elements=elements).build(
            spatial_discretization=sm.GVS.legendre(
                order=0, cells=8, strain_components=("kappa_z",)
            )
        )

    for model in (build(list(range(8))), build([7, 0], list(range(1, 7)))):
        correction = decompose_coordinate_impedance(model, 0.01)
        assert correction is not None
        u = correction.impedance_factor
        assert u.shape == (2, 8)
        local = correction.local_coordinate_impedance
        assert local.pairs.shape == local.coefficients.shape == (6, 2)
        cross = stiffness.copy()
        cross[1:7, 1:7] = 0
        np.testing.assert_allclose(u.T @ u, 0.0002 * cross)
        np.testing.assert_allclose(
            u.T @ correction.projected_spring_coefficients, cross
        )
        np.testing.assert_allclose(
            u.T @ correction.projected_preload + local.preload, stiffness @ rest
        )


def test_impedance_rank_and_cancellation() -> None:
    """Keep weak independent modes and remove null directions and cancelling pairs."""
    link = uniform_rod("rod", 0.25)
    targets = tuple(
        link.strain_coordinate(component="kappa_z", cell=i) for i in range(8)
    )
    choice = sm.GVS.legendre(order=0, cells=8, strain_components=("kappa_z",))
    direction = np.arange(1.0, 9.0)
    spring = sm.CoordinateImpedance(
        "spring",
        coordinates=targets,
        rest=direction,
        stiffness=np.outer(direction, direction),
        damping=np.zeros((8, 8)),
    )
    spec = sm.ModelSpec(link, passive_elements=(spring,))
    step = 0.01
    correction = decompose_coordinate_impedance(
        spec.build(spatial_discretization=choice), step
    )
    assert correction is not None
    assert correction.impedance_factor.shape == (1, 8)
    np.testing.assert_allclose(
        correction.impedance_factor.T @ correction.impedance_factor,
        step**2 * np.asarray(spring.stiffness),
    )
    pair = sm.CoordinateImpedance(
        "pair",
        coordinates=targets[:2],
        rest=(0.1, 0.2),
        stiffness=((1.0, 5e-11), (5e-11, 1e-20)),
        damping=np.zeros((2, 2)),
    )
    weak = spec.with_passive_elements(pair).build(spatial_discretization=choice)
    correction = decompose_coordinate_impedance(weak, step)
    assert correction is not None
    u = correction.impedance_factor
    assert u.shape == (2, 8)
    np.testing.assert_allclose((u.T @ u)[:2, :2], step**2 * np.asarray(pair.stiffness))
    opposing = sm.CoordinateImpedance(
        "opposing",
        coordinates=targets[:2],
        rest=(0.3, 0.4),
        stiffness=((1.0, -5e-11), (-5e-11, 1e-20)),
        damping=np.zeros((2, 2)),
    )
    uncoupled = spec.with_passive_elements(pair, opposing).build(
        spatial_discretization=choice
    )
    assert decompose_coordinate_impedance(uncoupled, step) is None
    terms = layout.build_dynamics_layout(uncoupled, 1).coordinate_impedance
    np.testing.assert_array_equal(terms.pairs, [[0, 0], [1, 1]])
    np.testing.assert_allclose(
        terms.preload[:2],
        np.asarray(pair.stiffness) @ pair.rest
        + np.asarray(opposing.stiffness) @ opposing.rest,
    )


def test_shared_metric_intervals() -> None:
    """Share all eight Gauss increments across the metric endpoints."""
    link = uniform_rod("rod", 0.2)
    gvs = sm.GVS.legendre(order=3, quadrature=sm.GaussLegendre(points=8))
    model = sm.ModelSpec(link).build(spatial_discretization=gvs)
    target = link.frame(s=[np.linspace(0.01, 0.19, 8).tolist()])
    for shared, count in ((True, 16), (False, 72)):
        motion = traversal.kinematics(model, 2, target, share_metric=shared)
        assert (
            np.count_nonzero(motion.steps[:, traversal.KIND] == traversal.BACKBONE)
            == count
        )


def test_gauss_motion_grid() -> None:
    """Reuse quadrature sites across cell, material and cross section boundaries."""
    rod = sm.LinkSpec(
        "tube",
        length=0.2,
        density=1000.0,
        cross_section=sm.CrossSectionProfile(
            (0.0, 0.4, 1.0),
            tuple(sm.CrossSection.circular(radius=r) for r in (0.01, 0.02, 0.01)),
        ),
        material=sm.MaterialProfile(
            (0.0, 0.8, 1.0),
            tuple(sm.IsotropicMaterial(e, 0.3) for e in (1e6, 2e6, 3e6)),
        ),
    )
    model = sm.ModelSpec(rod).build(
        spatial_discretization=sm.GVS.legendre(
            order=1, cells=2, quadrature=sm.GaussLegendre(points=2, intervals=2)
        )
    )
    grid = model.link_layouts[0].quadrature
    assert grid.boundaries == (0.0, 0.25, 0.4, 0.5, 0.75, 0.8, 1.0)
    edges = np.union1d(grid.boundaries, grid.fractions)
    path = traversal.kinematics(model, 1, rod.tip)
    rows = path.steps[1:]
    np.testing.assert_array_equal(rows[:, traversal.LOWER], edges[:-1])
    np.testing.assert_array_equal(rows[:, traversal.UPPER], edges[1:])
    np.testing.assert_array_equal(rows[:, traversal.CELL], edges[:-1] >= 0.5)
    np.testing.assert_array_equal(rows[:, traversal.PARENT], np.arange(len(rows)))

    dynamics = layout.build_dynamics_layout(model, 1)
    mass = dynamics.motion_traversal
    np.testing.assert_array_equal(mass.steps, path.steps[:-1])
    np.testing.assert_array_equal(mass.targets, np.searchsorted(edges, grid.fractions))
    np.testing.assert_array_equal(dynamics.mass_sites[:, layout.WEIGHT], grid.weights)


def test_gauss_frame_prefixes() -> None:
    """Reuse a complete path for earlier, partial and repeated frame requests."""
    rod = uniform_rod("rod", 0.2)
    model = sm.ModelSpec(rod).build(
        spatial_discretization=sm.GVS.legendre(
            order=1, quadrature=sm.GaussLegendre(points=3)
        )
    )
    first, middle, last = model.link_layouts[0].quadrature.fractions
    frames = rod.frame(fraction=[[1.0, 0.0, last, 0.3, middle, first, 0.3]])
    path = traversal.kinematics(model, 1, frames)
    np.testing.assert_array_equal(path.targets, [4, 0, 3, 5, 2, 1, 5])
    assert len(path.steps) == 6
    assert path.steps[5, traversal.PARENT] == 1
    assert path.reference_abscissas[0, 5] == 0.3


def test_inertia_site_ranges() -> None:
    """Compare each tile with independent walks from mass sites to the root."""
    for model in (
        mixed_rod_tree(),
        serial_model(),
        bending_rod(rolling=False, order=2),
    ):
        motion = layout.build_dynamics_layout(model, 1).mass_traversal
        # Interleave sites to exercise indexed ranges even on serial chains.
        motion = replace(
            motion, targets=np.random.default_rng(42).permutation(motion.targets)
        )
        count = model.num_generalized_velocities
        paths = []
        dofs = motion.velocity_ranges()
        for node in motion.targets:
            active = set()
            while node:
                active.update(range(*dofs[node]))
                node = int(motion.steps[node, traversal.PARENT])
            paths.append(active)
        for width in (1, 2, 3):
            ranges, indices = traversal.inertia_site_ranges(motion, count, width)
            tiles = [
                set(range(start, min(count, start + width)))
                for start in range(0, count, width)
            ]
            nested = all(path == set(range(len(path))) for path in paths)
            side = len(tiles)
            assert len(ranges) == (side if nested else side * (side + 1) // 2)
            for row, left in enumerate(tiles):
                for column, right in enumerate(tiles[: row + 1]):
                    first, size, offset = ranges[
                        row if nested else row * (row + 1) // 2 + column
                    ]
                    expected = [
                        site
                        for site, path in enumerate(paths)
                        if path & left and path & right
                    ]
                    actual = (
                        range(first, first + size)
                        if offset < 0
                        else indices[offset : offset + size]
                    )
                    assert list(actual) == expected


def test_terminal_motion_nodes() -> None:
    """Every independent sample depends only on a parent in the ordered pass."""
    for model in (
        serial_model(),
        mixed_rod_tree(),
        bending_rod(rolling=False, order=2),
    ):
        motion = layout.build_dynamics_layout(model, 1).motion_traversal
        internal, terminal = motion.partition_motion_nodes()
        np.testing.assert_array_equal(
            np.sort(np.concatenate((internal, terminal))),
            np.arange(1, len(motion.steps)),
        )
        parents = set(motion.steps[1:, traversal.PARENT].astype(int))
        assert parents <= set(internal) | {0}
        if len(terminal):
            assert set(internal) <= parents
        assert np.all(np.diff(internal) > 0)


def test_static_increment_identities() -> None:
    """Only remove fixed identity parents and permutations in traversal order."""
    model = sm.ModelSpec(uniform_rod("beam", 0.2)).build(
        spatial_discretization=sm.GVS.legendre(order=0, strain_components=("kappa_z",))
    )
    motion = layout.build_dynamics_layout(model, 1).motion_traversal
    assert motion.increments_in_world_frame
    assert motion.motion_groups.in_traversal_order
    assert not replace(
        motion.motion_groups, order=motion.motion_groups.order[::-1]
    ).in_traversal_order
    for row, column, value in (
        (0, traversal.KIND, traversal.FREE),
        (0, traversal.POSE + 3, 0.01),
        (2, traversal.PARENT, 1),
    ):
        changed = motion.steps.copy()
        changed[row, column] = value
        assert not replace(motion, steps=changed).increments_in_world_frame
