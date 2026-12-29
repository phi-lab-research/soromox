"""Resolve joint parameters, quadrature sites and attached masses in traversal order."""

from dataclasses import dataclass

import numpy as np

from ... import model as sm
from . import traversal
from .coordinate_impedance import assemble_coordinate_impedance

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


@dataclass
class DynamicsLayout:
    """Shared layout for the mass sites and elastic elements of one group.

    Args:
        motion_traversal: Motion traversal with a target at each mass site.
        mass_sites: Site geometry, quadrature weights and interpolation indices.
        scalar_joint_offsets: Velocity index, axis offset and passive field offset per scalar joint.
        coordinate_impedance: Preload, stiffness and damping coefficients by velocity row.
        elastic_energy_offset: Constant contribution to elastic energy in joules.
        rigid_site_ranges: Half-open site ranges reduced to rigid link inertias.
        supports_planar_inertia: Whether the whole mechanism admits planar inertia projection.
        planar_link_offsets: Packed offsets of links with a local xy restriction.
    """

    motion_traversal: traversal.Traversal
    """Motion nodes in parent order."""
    mass_sites: np.ndarray
    """One row per attached mass or quadrature point."""
    scalar_joint_offsets: np.ndarray
    """Velocity index and packed offsets of the axis and rest position per scalar joint."""
    coordinate_impedance: np.ndarray
    """Preload, stiffness and damping in generalized velocity order."""
    elastic_energy_offset: float
    """Elastic energy offset in joules."""
    rigid_site_ranges: tuple[tuple[int, int], ...]
    """Start and exclusive stop of each rigid aggregate in quadrature order."""
    supports_planar_inertia: bool
    """Use the planar inertia formula for an isolated fixed planar rod."""
    planar_link_offsets: tuple[int, ...]
    """Start of each planar link block for reference strain validation."""


def build_dynamics_layout(
    model: sm.Model,
    num_worlds: int,
    *,
    reduce_rigid: bool = True,
    sample_polynomials: bool = False,
    frame_rows: tuple[int, ...] | None = None,
) -> DynamicsLayout:
    """Map physical masses and springs to motion nodes and velocity slices.

    Args:
        model: Validated open kinematic tree.
        num_worlds: Number of instances in the group.
        reduce_rigid: Collapse fixed shape inertia on the owning base.
        sample_polynomials: Cache shared modes at fixed fractional sites.
        frame_rows: Original rows of world-dependent physical mounts.

    Returns:
        Topology and offsets. Numerical parameters stay in the caller arrays.
    """
    builder = traversal.Builder(model, num_worlds, frame_rows)
    scalar_joint_offsets = []
    for motion in model.joint_layouts:
        joint = motion.joint
        if joint.kind in ("fixed", "planar", "free"):
            continue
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
            "young_modulus",
            "poisson_ratio",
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
                )
            )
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
        mass_sites.append((BODY, builder.width, *([0.0] * 11)))
        builder.add_field(owner, "mass")
        builder.add_field(owner, "com", 3)
        builder.add_field(owner, "inertia_com", 9)
    return DynamicsLayout(
        builder.finish(targets, sample_polynomials=sample_polynomials),
        np.asarray(mass_sites, float),
        np.array(scalar_joint_offsets, np.int32).reshape(-1, 3),
        assemble_coordinate_impedance(model),
        sum(
            0.5 * np.asarray(x.rest) @ np.asarray(x.stiffness) @ np.asarray(x.rest)
            for x in model.spec.passive_elements
            if isinstance(x, sm.CoordinateImpedance)
        ),
        tuple(groups),
        bool(
            len(model.link_layouts) == 1
            and model.spec.root.strain_plane == "xy"
            and not groups
            and not model.spec.inertias
            and model.spec.root_joint.kind == "fixed"
            and model.spec.root_joint.parent_xform == sm.Transform()
            and model.spec.root_joint.child_xform == sm.Transform()
        ),
        tuple(builder.offsets[x] for x in model.spec.links if x.strain_plane == "xy"),
    )
