"""Resolve joint parameters, quadrature sites and attached masses in traversal order."""

from dataclasses import dataclass, replace

import numpy as np

from ... import model as sm
from . import traversal
from .blocks import BlockSchedule, elimination_schedule
from .constitutive_laws import section_metadata
from .coordinate_impedance import (
    CoordinateImpedanceTerms,
    assemble_coordinate_impedance,
)

BODY, RECTANGLE, CIRCLE, ELLIPSE = range(4)
# Site metadata, common to host and device.
SHAPE, FIELD, LENGTH, FRACTION, WEIGHT = range(5)
(
    SECTION_COUNT,
    SECTION_LEFT,
    SECTION_WEIGHT,
    MATERIAL_COUNT,
    MATERIAL_LEFT,
    MATERIAL_WEIGHT,
    INNER_Y,
    INNER_Z,
) = range(5, 13)
(
    SHEAR_MODULUS_INPUT,
    SHEAR_Y,
    SHEAR_Z,
    TORSION,
    TABLE_Y,
    TABLE_Z,
    COMPLIANCE_Y,
    COMPLIANCE_Z,
    SLOPE_Y,
    SLOPE_Z,
) = range(13, 23)
SITE_WIDTH = 23


def interval(knots: tuple[float, ...], fraction: float) -> tuple[int, int, float]:
    """Locate a sample in a linear profile.

    Args:
        knots: Breakpoints or one constant node.
        fraction: Normalized abscissa.

    Returns:
        Profile width, left index and interpolation weight.
    """
    if len(knots) == 1:
        return 1, 0, 0.0
    index = int(np.searchsorted(knots, fraction, side="right")) - 1
    return (
        len(knots),
        index,
        (fraction - knots[index]) / (knots[index + 1] - knots[index]),
    )


# Body, material and joint parameter offsets relative to their blocks.
MASS, COM, INERTIA_COM = 0, 1, 4
DENSITY, YOUNG, POISSON, ANGLE, HEIGHT, WIDTH = range(6)
REST, STIFFNESS, DAMPING, ARMATURE = range(4)


@dataclass(frozen=True)
class MassSiteLayout:
    """Select contributions from the physical mass table in source order.

    Attributes:
        active_site_indices: Original row of each deformable sample, attached
            mass and rigid aggregate, in projection order.
        rigid_site_ranges: Half-open quadrature ranges per rigid link. The
            first row represents the combined inertia at the link base.
        material_site_indices: Physical rows that contribute strain forces.
    """

    active_site_indices: np.ndarray
    rigid_site_ranges: tuple[tuple[int, int], ...]
    material_site_indices: np.ndarray


def build_mass_site_layout(
    num_sites: int, num_samples: int, rigid_site_ranges: tuple[tuple[int, int], ...]
) -> MassSiteLayout:
    """Separate quadrature for inertia updates from projection at each step.

    Args:
        num_sites: Physical row count including attachments.
        num_samples: Number of quadrature rows preceding the attachments.
        rigid_site_ranges: Rigid link sample ranges in declaration order.

    Returns:
        Ordered selections shared by both solvers and backends.
    """
    active = np.ones(num_sites, dtype=bool)
    material = np.ones(num_samples, dtype=bool)
    for first, stop in rigid_site_ranges:
        active[first + 1 : stop] = False
        material[first:stop] = False
    return MassSiteLayout(
        np.flatnonzero(active).astype(np.int32),
        rigid_site_ranges,
        np.flatnonzero(material).astype(np.int32),
    )


@dataclass
class DynamicsLayout:
    """Shared layout for the mass sites and elastic elements of one group.

    Args:
        motion_traversal: Motion traversal with a target at each mass site.
        mass_sites: Site geometry, quadrature weights and interpolation indices.
        scalar_joint_offsets: Velocity index, axis offset and passive field offset per scalar joint.
        coordinate_impedance: Preload, stiffness and damping coefficients by velocity row.
        elastic_energy_offset: Constant contribution to elastic energy in joules.
        site_layout: Active projection rows and distributed inertia ranges.
        supports_planar_inertia: Whether the whole mechanism admits planar inertia projection.
        closure_nodes: Moving closure frames mapped to traversal nodes.
        planar_link_offsets: Packed offsets of links with a local xy restriction.
    """

    motion_traversal: traversal.Traversal
    """Motion nodes in parent order."""
    mass_sites: np.ndarray
    """One row per attached mass or quadrature point."""
    scalar_joint_offsets: np.ndarray
    """Velocity index and packed offsets of the axis and rest position per scalar joint."""
    coordinate_impedance: CoordinateImpedanceTerms
    """Preload, stiffness and damping in generalized velocity order."""
    elastic_energy_offset: float
    """Elastic energy offset in joules."""
    site_layout: MassSiteLayout
    """Physical rows contributing to motion and material forces."""
    supports_planar_inertia: bool
    """Use planar inertia when all motion stays in the xy plane."""
    closure_nodes: dict[sm.Frame, int]
    """Frame targets outside the mass site table."""
    planar_link_offsets: tuple[int, ...]
    """Start of each planar link block for reference strain validation."""

    def validate_inertia_rank(self, num_dofs: int) -> None:
        """Reject physical solves when even the maximum possible rank is insufficient.

        Each sampled inertia acts on a six dimensional twist. Each scalar joint
        can add at most one independent armature direction. A positive pivot
        from roundoff cannot compensate for a missing direction.

        Args:
            num_dofs: Number of independent generalized velocities.

        Returns:
            None. Numerical pivot checks still run during factorization.

        Raises:
            ValueError: If the mass matrix must be singular for every world.
        """
        rank_bound = 6 * len(self.site_layout.active_site_indices) + len(
            self.scalar_joint_offsets
        )
        if rank_bound < num_dofs:
            raise ValueError(
                f"Physical inertia is singular (rank at most {rank_bound} for {num_dofs} DOFs). "
                "Increase the number of quadrature points or reduce the strain basis."
            )

    @property
    def mass_traversal(self) -> traversal.Traversal:
        """Select the motion target of each projected mass.

        Returns:
            One target per active site, retaining all original motion nodes.
        """
        if not self.site_layout.rigid_site_ranges:
            return self.motion_traversal
        return replace(
            self.motion_traversal,
            targets=self.motion_traversal.targets[self.site_layout.active_site_indices],
        )


def build_dynamics_layout(
    model: sm.Model,
    num_worlds: int,
    *,
    reduce_rigid: bool = True,
    sample_polynomials: bool = False,
    include_closures: bool = False,
    frame_rows: tuple[int, ...] | None = None,
) -> DynamicsLayout:
    """Map physical masses and springs to motion nodes and velocity slices.

    Args:
        model: Validated open kinematic tree.
        num_worlds: Number of instances in the group.
        reduce_rigid: Collapse fixed shape inertia on the owning base.
        sample_polynomials: Cache shared modes at fixed fractional sites.
        include_closures: Share motion with closure equations for this evaluation.
        frame_rows: Original rows of world-dependent physical mounts.

    Returns:
        Topology and offsets. Numerical parameters stay in the caller arrays.
    """
    builder = traversal.Builder(model, num_worlds, frame_rows)
    scalar_joint_offsets = []
    for joint, motion in model._scalar_joint_layouts.items():
        scalar_joint_offsets.append(
            (motion.v.start, builder.offsets[joint], builder.width)
        )
        for name in ("rest", "stiffness", "damping", "armature"):
            builder.add_field(joint, name)
    targets = []
    mass_sites = []
    groups = []
    for link_layout in model.link_layouts:
        link = link_layout.link
        grid = link_layout.quadrature
        if grid is None:
            continue
        section = link.cross_section
        knots = (0.0,)
        sections = (section,)
        if isinstance(section, sm.CrossSectionProfile):
            knots = section.knots
            sections = section.cross_sections
            section = sections[0]
        material = link.material
        material_knots = (
            material.knots if isinstance(material, sm.MaterialProfile) else (0.0,)
        )
        cavity = np.array([(x.inner_dimensions or (0.0,)) * 2 for x in sections])[:, :2]
        assert isinstance(section, sm.CrossSection)
        shape, dimensions = {
            "rectangular": (RECTANGLE, ("height", "width")),
            "circular": (CIRCLE, ("radius",)),
            "elliptical": (ELLIPSE, ("semi_major", "semi_minor")),
        }[section.shape]
        field = builder.width
        for name in (
            "density",
            *material.parameter_names,
            "cross_section_angle",
        ):
            builder.add_field(
                link,
                name,
                1
                if name == "density"
                else len(knots)
                if name == "cross_section_angle"
                else len(material_knots),
            )
        for dimension in dimensions:
            builder.add_field(link, "cross_section_" + dimension, len(knots))
        rigid = reduce_rigid and link_layout.spatial_discretization.basis is None
        if rigid:
            groups.append((len(mass_sites), len(mass_sites) + len(grid.fractions)))
        for fraction, weight in zip(grid.fractions, grid.weights, strict=True):
            targets.append(
                builder.frame(link.base if rigid else link.frame(fraction=fraction))
            )
            inner = [np.interp(fraction, knots, values) for values in cavity.T]
            mass_sites.append(
                (
                    shape,
                    field,
                    builder.offsets[link],
                    fraction,
                    weight,
                    *interval(knots, fraction),
                    *interval(material_knots, fraction),
                    *inner,
                    "shear_modulus" in material.parameter_names,
                    *section_metadata(
                        link.constitutive_law, sections, knots, fraction, inner
                    ),
                )
            )
    num_samples = len(mass_sites)
    bodies = [
        (item.link, item.link.base)
        for item in model.link_layouts
        if item.quadrature is None
    ]
    for owner, frame in [
        *bodies,
        *[(body, body.frame) for body in model.spec.inertias],
    ]:
        targets.append(builder.frame(frame))
        mass_sites.append((BODY, builder.width, *([0.0] * (SITE_WIDTH - 2))))
        builder.add_field(owner, "mass")
        builder.add_field(owner, "com", 3)
        builder.add_field(owner, "inertia_com", 9)
    closure_nodes = builder.closure_nodes() if include_closures else {}
    motion_traversal = builder.finish(targets, sample_polynomials=sample_polynomials)
    return DynamicsLayout(
        motion_traversal,
        np.asarray(mass_sites, float),
        np.array(scalar_joint_offsets, np.int32).reshape(-1, 3),
        assemble_coordinate_impedance(model),
        sum(
            0.5 * np.asarray(x.rest) @ np.asarray(x.stiffness) @ np.asarray(x.rest)
            for x in model.spec.passive_elements
            if isinstance(x, sm.CoordinateImpedance)
        ),
        build_mass_site_layout(len(mass_sites), num_samples, tuple(groups)),
        motion_traversal.is_planar,
        closure_nodes,
        tuple(builder.offsets[x] for x in model.spec.links if x.strain_plane == "xy"),
    )


def impedance_block_schedule(
    model: sm.Model, num_worlds: int, frame_rows: tuple[int, ...] | None
) -> BlockSchedule | None:
    """Resolve the elimination order only when clipped mounts can merge cells.

    Args:
        model: Mechanism with coordinate impedance.
        num_worlds: Number of worlds in this group.
        frame_rows: Original world rows for the physical mounts.

    Returns:
        The actual schedule for potentially merged cells, otherwise None
        to use the independent joint and cell ranges directly.
    """
    frames = [edge.parent for edge in model.spec.connections]
    frames.extend(body.frame for body in model.spec.inertias)
    clipped = {
        frame.owner
        for frame in frames
        if frame.binding == sm.FrameBinding.ABSCISSA
        or isinstance(frame.coordinate, tuple)
    }
    if not clipped or not any(
        link.link in clipped
        and link.spatial_discretization is not None
        and link.spatial_discretization.cells > 1
        for link in model.link_layouts
    ):
        return None
    description = build_dynamics_layout(model, num_worlds, frame_rows=frame_rows)
    return elimination_schedule(
        description.motion_traversal,
        description.coordinate_impedance.coupled_joint_blocks,
    )
