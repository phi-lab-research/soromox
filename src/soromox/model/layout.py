"""Resolve tree traversal, joint and strain coordinates and sampling grids."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .actuation.passive import CoordinateImpedance
from .cross_sections import CrossSectionProfile, MaterialProfile
from .quadrature import QuadratureLayout
from .spatial_discretization import GVS
from .specs import Coordinate, JointSpec, LinkSpec
from .strain_basis import _COMPONENTS

if TYPE_CHECKING:
    from .graph import ModelSpec


@dataclass(frozen=True, slots=True)
class JointLayout:
    """Locate a joint's coordinates in one world's state.

    A free root stores (qx, qy, qz, qw, x, y, z) and world velocities
    (ωx, ωy, ωz, vx, vy, vz) at the base origin. A planar root stores
    (θ, x, y) and (ωz, vx, vy). Compound coordinates follow motion order.

    Args:
        joint: Physical joint, including the world mount for the root.
        q: Configuration slice of this joint.
        v: Velocity slice of this joint.
    """

    joint: JointSpec
    """Physical joint in the original graph."""
    q: slice
    """Joint positions in the configuration vector."""
    v: slice
    """Joint velocities in the velocity vector."""

    @property
    def scalar_motions(self) -> tuple[JointLayout, ...]:
        """Expand a joint in application order without inserting bodies.

        Returns:
            Individual motion slices, empty for fixed and floating mounts.
        """
        if self.joint.axis is not None:
            return (self,)
        return tuple(
            JointLayout(
                motion,
                slice(self.q.start + i, self.q.start + i + 1),
                slice(self.v.start + i, self.v.start + i + 1),
            )
            for i, motion in enumerate(self.joint.motions)
        )


@dataclass(frozen=True, slots=True)
class LinkLayout:
    """Locate a link's strain coefficients and integration grid.

    Coefficients follow cell, component and mode order.
    Rigid links have empty strain slices.

    Args:
        link: Physical link in the original graph.
        parent_index: Parent index in Model.link_layouts, or None at the root.
        spatial_discretization: GVS choice, or None for a prescribed body.
        quadrature: Reference grid for a backbone, or None for a body.
        q: Configuration slice of the strain coefficients.
        v: Velocity slice of the strain coefficients.
    """

    link: LinkSpec
    """Physical link in the original graph."""
    parent_index: int | None
    """Index of the parent link, or None for the world."""
    spatial_discretization: GVS | None
    """Strain space of the backbone, including the empty basis."""
    quadrature: QuadratureLayout | None
    """Integration grid shared by mechanics and internal transmission spans."""
    q: slice
    """Strain coefficients in the configuration vector."""
    v: slice
    """Strain rates in the velocity vector."""


def _joint_widths(joint: JointSpec) -> tuple[int, int]:
    """Resolve joint configuration and tangent dimensions.

    Args:
        joint: Validated incoming joint.

    Returns:
        Configuration width followed by velocity width.
    """
    if joint.kind == "free":
        return 7, 6
    if joint.kind == "planar":
        return 3, 3
    if joint.kind == "fixed":
        return 0, 0
    if joint.kind == "compound":
        return len(joint.motions), len(joint.motions)
    return 1, 1


def _resolve_choices(
    spec: ModelSpec, spatial_discretization: GVS | Mapping[LinkSpec, GVS] | None
) -> dict[LinkSpec, GVS]:
    """Associate a spatial discretization with each rod by physical identity.

    Args:
        spec: Validated physical graph.
        spatial_discretization: Shared choice or complete rod mapping.

    Returns:
        A fresh dictionary with one entry per backbone.

    Raises:
        TypeError: If a spatial discretization has an unsupported type.
        ValueError: If a target is missing, foreign or lacks a backbone.
    """
    rods = {link for link in spec.links if link.length is not None}
    if isinstance(spatial_discretization, GVS):
        return dict.fromkeys(rods, spatial_discretization)
    if spatial_discretization is None:
        spatial_discretization = {}
    if not isinstance(spatial_discretization, Mapping):
        raise TypeError("spatial_discretization requires a GVS or a link mapping")
    choices = dict(spatial_discretization)
    for link, choice in choices.items():
        if link not in rods:
            raise ValueError(
                "Spatial discretization target must be a rod in this model"
            )
        if not isinstance(choice, GVS):
            raise TypeError(f"Expected a GVS discretization for {link.name!r}")
    if missing := rods.difference(choices):
        names = ", ".join(sorted(link.name for link in missing))
        raise ValueError(f"Missing spatial discretization for: {names}")
    return choices


def resolve_layout(
    spec: ModelSpec, spatial_discretization: GVS | Mapping[LinkSpec, GVS] | None
) -> tuple[tuple[LinkLayout, ...], tuple[JointLayout, ...]]:
    """Assign contiguous state blocks in stable depth-first traversal order.

    Args:
        spec: Rooted physical mechanism.
        spatial_discretization: A shared basis or one choice per backbone.

    Returns:
        Link and joint layouts in the same traversal order. Each joint
        precedes its child link in the state. Closures take no coordinates.

    Raises:
        TypeError: If a spatial discretization has the wrong type.
        ValueError: If coverage, plane or quadrature validation fails.
    """
    choices = _resolve_choices(spec, spatial_discretization)
    children = defaultdict(list)
    for edge in spec.connections:
        children[edge.parent.owner].append((edge.child, edge.joint))

    links = []
    joints = []
    pending: list[tuple[LinkSpec, JointSpec, int | None]] = [
        (spec.root, spec.root_joint, None)
    ]
    num_coordinates = num_dofs = 0
    while pending:
        link, joint, parent = pending.pop()
        choice = choices.get(link)
        grid = None
        width = 0
        if choice is not None:
            cross_section = link.cross_section
            splits = (
                cross_section.knots[1:-1]
                if isinstance(cross_section, CrossSectionProfile)
                else ()
            )
            if isinstance(link.material, MaterialProfile):
                splits = tuple(sorted(set(splits) | set(link.material.knots[1:-1])))
            grid = choice._resolve(strain_plane=link.strain_plane, breakpoints=splits)
            width = choice.num_coordinates

        joint_num_coordinates, joint_num_dofs = _joint_widths(joint)
        q_start, v_start = (
            num_coordinates + joint_num_coordinates,
            num_dofs + joint_num_dofs,
        )
        index = len(links)
        joints.append(
            JointLayout(
                joint=joint,
                q=slice(num_coordinates, q_start),
                v=slice(num_dofs, v_start),
            )
        )
        links.append(
            LinkLayout(
                link=link,
                parent_index=parent,
                spatial_discretization=choice,
                quadrature=grid,
                q=slice(q_start, q_start + width),
                v=slice(v_start, v_start + width),
            )
        )
        num_coordinates, num_dofs = q_start + width, v_start + width
        for child, mount in reversed(children.get(link, ())):
            pending.append((child, mount, index))
    return tuple(links), tuple(joints)


def strain_offset(
    layout: LinkLayout, target: Coordinate, columns: dict[tuple[int, int], int]
) -> int:
    """Locate a strain mode within a link's state.

    Args:
        layout: Link selected by the coordinate.
        target: Cell, component and mode in the specified basis.
        columns: Lookup shared by selections of this link in a single build.

    Returns:
        Local position and velocity offset in the link.

    Raises:
        ValueError: If the link is rigid or the cell or mode is absent.
    """
    choice = layout.spatial_discretization
    if choice is None or choice.basis is None:
        raise ValueError(f"Rigid link {layout.link.name!r} has no strain coordinates")
    if target.cell >= choice.cells:
        raise ValueError(f"Missing strain cell {target.cell} on {layout.link.name!r}")
    if not columns:
        columns.update((pair, i) for i, pair in enumerate(choice.basis.columns))
    assert target.component is not None
    column = (_COMPONENTS.index(target.component), target.mode)
    if column not in columns:
        raise ValueError(
            f"Missing {target.component} mode {target.mode} on {layout.link.name!r}"
        )
    return target.cell * len(columns) + columns[column]


def resolve_impedance_indices(
    spec: ModelSpec,
    links: tuple[LinkLayout, ...],
    motions: Mapping[JointSpec, JointLayout],
) -> dict[CoordinateImpedance, tuple[int, ...]]:
    """Bind each passive matrix to its ordered generalized velocity rows.

    Args:
        spec: Physical graph with validated coordinate owners.
        links: Discretized links in traversal order.
        motions: Scalar joint motions with their resolved slices.

    Returns:
        Velocity indices for each element. A free root contributes six
        velocity entries even though its configuration occupies seven.

    Raises:
        ValueError: If a strain target is absent from the selected basis or cells.
    """
    if not spec.passive_elements:
        return {}
    by_link = {layout.link: layout for layout in links}
    column_offsets: dict[LinkSpec, dict[tuple[int, int], int]] = {}
    resolved = {}
    for element in spec.passive_elements:
        if not isinstance(element, CoordinateImpedance):
            continue
        indices = []
        for target in element.coordinates:
            if isinstance(target.owner, JointSpec):
                indices.append(motions[target.motion or target.owner].v.start)
                continue
            link = by_link[target.owner]
            indices.append(
                link.v.start
                + strain_offset(
                    link, target, column_offsets.setdefault(target.owner, {})
                )
            )
        resolved[element] = tuple(indices)
    return resolved
