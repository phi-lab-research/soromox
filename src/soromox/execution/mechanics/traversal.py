"""Lower tree connectivity and material frames to shared SE(3) increments."""

from bisect import bisect_left, bisect_right
from collections.abc import Iterable
from dataclasses import dataclass, replace
from functools import cached_property
from typing import Any

import numpy as np

from ... import model as sm
from ..queries import UnsupportedQueryError
from .strain_basis import (
    PolynomialBasisLayout,
    StrainBasisLayout,
    StrainBasisTable,
    pack_coefficients,
    prepare_strain_basis,
    sample_strain_basis,
)

# Scalar columns of a step. Basis offsets follow the fixed pose.
(
    PARENT,
    KIND,
    FIELD,
    START,
    STOP,
    IS_VARIABLE_STRAIN,
    CELLS,
    CELL,
    LOWER,
    UPPER,
    IS_ABSOLUTE_ABSCISSA,
    IS_PLANAR,
    POSE,
) = range(13)
COEFFICIENT_START = POSE + 16
NORMALIZE = COEFFICIENT_START + 1
DEGREE = NORMALIZE + 1
SAMPLE_START = DEGREE + 1
# Columns in each sampled mode row.
LEFT, RIGHT, END = range(3)
FIXED, REVOLUTE, PRISMATIC, BACKBONE, PLANAR, FREE, SCREW = range(7)
_SCALAR_KINDS = {"revolute": REVOLUTE, "prismatic": PRISMATIC, "screw": SCREW}


@dataclass(frozen=True)
class StrainGroup:
    """Backbone intervals that share an integration rule and exponential.

    Attributes:
        indices: Row indices in the original traversal.
        variable: Use two Gauss points for variable strain.
        planar: Use the planar exponential in the local xy plane.
    """

    indices: np.ndarray
    variable: bool
    planar: bool


@dataclass(frozen=True)
class MotionGroups:
    """Static row indices for evaluating increments by operation.

    Attributes:
        fixed: Constant poses and mounts for free and planar roots.
        strain: Nonempty batches of backbone intervals.
        joints: Revolute and prismatic rows with a three-component axis.
        screws: Screw rows with a signed pitch following the axis.
        order: Gather from the concatenated batches back to traversal order.
    """

    fixed: np.ndarray
    strain: tuple[StrainGroup, ...]
    joints: np.ndarray
    screws: np.ndarray
    order: np.ndarray

    @cached_property
    def in_traversal_order(self) -> bool:
        """Check whether grouped motion results need reordering.

        Returns:
            True when the batches already follow traversal order.
        """
        return np.array_equal(self.order, np.arange(self.order.size))

    @classmethod
    def from_steps(cls, steps: np.ndarray) -> "MotionGroups":
        """Partition a traversal by the operation performed at each node.

        Args:
            steps: Static traversal rows in parent order.

        Returns:
            Nonempty strain batches, scalar joints, and the remaining poses.
            Free and planar roots start from their fixed mounting transforms.
        """
        kinds = steps[:, KIND]
        fixed = np.flatnonzero(np.isin(kinds, (FIXED, PLANAR, FREE)))
        joints = np.flatnonzero(np.isin(kinds, (REVOLUTE, PRISMATIC)))
        screws = np.flatnonzero(kinds == SCREW)
        strain = []
        for variable in (False, True):
            for planar in (True, False):
                indices = np.flatnonzero(
                    (kinds == BACKBONE)
                    & (steps[:, IS_VARIABLE_STRAIN] == variable)
                    & (steps[:, IS_PLANAR] == planar)
                )
                if len(indices):
                    strain.append(StrainGroup(indices, variable, planar))
        packed = np.concatenate(
            (fixed, *(group.indices for group in strain), joints, screws)
        )
        return cls(
            fixed,
            tuple(strain),
            joints,
            screws,
            np.argsort(packed),
        )


@dataclass
class Traversal:
    """Parent ordered increments and the nodes selected by one query.

    Node zero is the identity. Coordinates are stored separately because a
    material attachment can occupy a different position in each world.
    """

    fields: tuple
    width: int
    steps: np.ndarray
    reference_abscissas: np.ndarray
    """Endpoint per world and node, in meters for absolute abscissas and fractions otherwise."""
    targets: np.ndarray
    sample_shape: tuple[int, ...]
    strain_basis: StrainBasisTable
    dof_indices: np.ndarray | None = None
    """Model velocity indices of compact frame columns, or None for all columns."""

    root_translations: tuple[int, ...] = ()
    """Mount and joint increments translating the entire mechanism."""

    metric_grid_start: int = 0
    """First shared interval of a metric frame grid, or zero for static parents."""

    @cached_property
    def increments_in_world_frame(self) -> bool:
        """Check whether motion increments need composition with a parent pose.

        Returns:
            True when every increment starts directly at the fixed world origin.
        """
        return bool(
            not self.metric_grid_start
            and self.steps[0, KIND] == FIXED
            and np.array_equal(self.steps[0, POSE:COEFFICIENT_START], np.eye(4).ravel())
            and np.all(self.steps[1:, PARENT] == 0)
        )

    @cached_property
    def is_planar(self) -> bool:
        """Check whether every increment preserves the world xy plane.

        Returns:
            True for planar strain with fixed in-plane connections. Editable
            joint axes and floating roots require full spatial transport.
        """
        groups = self.motion_groups
        if not groups.strain or not all(group.planar for group in groups.strain):
            return False
        if len(groups.fixed) + sum(len(g.indices) for g in groups.strain) != len(
            self.steps
        ):
            return False
        fixed = self.steps[groups.fixed]
        poses = fixed[:, POSE:COEFFICIENT_START].reshape(-1, 4, 4)
        return bool(
            np.all(fixed[:, KIND] == FIXED)
            and np.all(poses[:, 2] == [0, 0, 1, 0])
            and np.all(poses[:, :2, 2] == 0)
        )

    @cached_property
    def motion_groups(self) -> MotionGroups:
        """Group the increments without duplicating tables for other backends.

        Returns:
            Static operation batches and their inverse permutation.
        """
        return MotionGroups.from_steps(self.steps)

    def compact(self) -> "Traversal":
        """Restrict frame evaluation to coordinates affecting at least one sample.

        Returns:
            A traversal with contiguous local ranges and a map back to model
            columns. Full paths retain the original coordinate layout.
        """
        num_dofs = len(self.strain_basis.components)
        active = np.zeros(num_dofs, dtype=bool)
        for start, stop in self.velocity_ranges():
            active[start:stop] = True
        if active.all():
            return self
        indices = np.flatnonzero(active).astype(np.int32)
        steps = self.steps.copy()
        offsets = np.concatenate(([0], active.cumsum()))
        steps[:, [START, STOP]] = offsets[steps[:, [START, STOP]].astype(int)]
        basis = replace(
            self.strain_basis, components=self.strain_basis.components[indices]
        )
        return replace(self, steps=steps, strain_basis=basis, dof_indices=indices)

    def partition_motion_nodes(self) -> tuple[np.ndarray, np.ndarray]:
        """Identify the ordered dependencies and independent terminal nodes.

        Returns:
            Parent nodes in traversal order, then childless nodes. Each nonroot
            node appears once. A chain keeps its sole tip in traversal order.
        """
        nodes = np.arange(1, len(self.steps), dtype=np.int32)
        parents = self.steps[1:, PARENT].astype(np.int32)
        internal = np.zeros(len(self.steps), dtype=bool)
        internal[parents] = True
        leaves = nodes[~internal[1:]]
        if len(leaves) <= 1:
            return nodes, nodes[:0]
        return nodes[internal[1:]], leaves

    def velocity_ranges(self) -> np.ndarray:
        """Resolve the velocity slice of each increment, including the root.

        Returns:
            Start and exclusive stop indices in traversal order.
        """
        ranges = self.steps[:, [START, STOP]].astype(np.int32)
        kinds = self.steps[:, KIND]
        ranges[kinds == FREE, 1] = 6
        ranges[kinds == PLANAR, 1] = 3
        return ranges


def active_velocity_dofs_by_node(
    motion: Traversal,
) -> tuple[np.ndarray, np.ndarray]:
    """Find the velocity columns that can move each mass site.

    Args:
        motion: Parent ordered increments with local velocity ranges.

    Returns:
        Count and lookup offset for each node, plus packed indices for paths
        with gaps. A negative offset identifies the contiguous prefix, so
        serial mechanisms need no column index storage.
    """
    ranges = np.zeros((len(motion.steps), 2), dtype=np.int32)
    ranges[:, 1] = -1
    indices: list[int] = []
    paths: dict[tuple[int, ...], int] = {}
    for node, (start, stop) in enumerate(motion.velocity_ranges()):
        if not node:
            continue
        parent = int(motion.steps[node, PARENT])
        count, offset = ranges[parent]
        if start == stop:
            ranges[node] = count, offset
        elif offset < 0 and start <= count:
            ranges[node, 0] = max(stop, count)
        else:
            inherited = range(count) if offset < 0 else indices[offset : offset + count]
            path = tuple(sorted(set(inherited).union(range(start, stop))))
            if path not in paths:
                paths[path] = len(indices)
                indices.extend(path)
            ranges[node] = len(path), paths[path]
    return ranges, np.asarray(indices, dtype=np.int32)


def inertia_site_ranges(
    motion: Traversal, num_dofs: int, tile_width: int
) -> tuple[np.ndarray, np.ndarray]:
    """Find the common descendant sites for each lower triangular tile.

    Args:
        motion: Motion nodes with one target per active mass.
        num_dofs: Generalized velocity count.
        tile_width: Number of velocity coordinates along each tile axis.

    Returns:
        First site, count and optional lookup offset per tile row when all
        active columns are prefixes, otherwise per lower triangular tile,
        followed by packed site IDs for noncontiguous sets. A negative offset
        selects a contiguous interval. Identical sets share one lookup.
    """
    ranges, indices = active_velocity_dofs_by_node(motion)
    side = (num_dofs + tile_width - 1) // tile_width
    masks = [0] * side
    targets = ranges[motion.targets]
    nested = np.all(targets[:, 1] < 0)
    if nested:
        # A site contributing to row r also contributes to all earlier columns.
        # Record its last active row, then accumulate the suffix unions once.
        for site, count in enumerate(targets[:, 0].tolist()):
            if count:
                masks[(count - 1) // tile_width] |= 1 << site
        for row in range(side - 2, -1, -1):
            masks[row] |= masks[row + 1]
    else:
        for site, (count, offset) in enumerate(targets):
            active = range(count) if offset < 0 else indices[offset : offset + count]
            for tile in {int(index) // tile_width for index in active}:
                masks[tile] |= 1 << site
    shared: dict[int, tuple[int, int, int]] = {0: (0, 0, -1)}
    packed: list[int] = []
    bounds = []
    for row, mask in enumerate(masks):
        for other in (mask,) if nested else masks[: row + 1]:
            common = mask & other
            if common not in shared:
                first = (common & -common).bit_length() - 1
                count = common.bit_count()
                offset = -1
                if common.bit_length() != first + count:
                    offset = len(packed)
                    packed.extend(
                        i
                        for i in range(first, common.bit_length())
                        if common & (1 << i)
                    )
                shared[common] = (first, count, offset)
            bounds.append(shared[common])
    return np.asarray(bounds, dtype=np.int32).reshape(-1, 3), np.asarray(
        packed, dtype=np.int32
    )


@dataclass
class _BackboneIntegrationPath:
    """Track the common path from one link base through its resolved grid.

    Attributes:
        boundaries: Normalized endpoints of the motion increments.
        cell_indices: Strain cell owning each increment.
        boundary_nodes: Traversal indices of the boundaries reached so far,
            starting at the base. Partial frame increments stay independent.
    """

    boundaries: tuple[float, ...]
    cell_indices: tuple[int, ...]
    boundary_nodes: list[int]

    @classmethod
    def from_link(cls, link: sm.LinkLayout, base: int) -> "_BackboneIntegrationPath":
        """Resolve the path once for all sites on a link.

        Args:
            link: Link with a resolved spatial discretization.
            base: Traversal index of its entrance pose.

        Returns:
            One exact increment per constant strain cell, or Magnus
            increments between Gauss sites and quadrature boundaries.
        """
        gvs, grid = link.spatial_discretization, link.quadrature
        assert gvs is not None and grid is not None
        if gvs.is_constant:
            cell_indices = tuple(range(gvs.cells))
            return cls(
                tuple(i / gvs.cells for i in range(gvs.cells + 1)), cell_indices, [base]
            )

        # Each span ends with a zero-weight boundary. Reuse the exact node
        # fractions so a mass site never introduces a second, clipped step.
        points = gvs.quadrature.points
        boundaries = [0.0]
        cell_indices = []
        for i, right in enumerate(grid.boundaries[1:]):
            start = i * points
            boundaries.extend(grid.fractions[start : start + points])
            boundaries.append(right)
            cell_indices.extend([grid.cell_indices[start]] * (points + 1))
        return cls(tuple(boundaries), tuple(cell_indices), [base])


class Builder:
    """Share common ancestors across sampled frames and inertias."""

    def __init__(
        self,
        model: sm.Model,
        num_worlds: int,
        frame_rows: tuple[int, ...] | None = None,
        *,
        target: sm.Frame | None = None,
    ) -> None:
        """Resolve field offsets in traversal order.

        Args:
            model: Built model of an open tree.
            num_worlds: Number of worlds in this group.
            frame_rows: Source rows of per-world physical mounts after regrouping.
            target: Restrict preparation to the ancestors of this frame for kinematics.

        Returns:
            None. Initialize the identity node and physical fields.
        """
        self.metric_grid_start = 0
        self.frame_rows = frame_rows
        self.model = model
        self.num_worlds = num_worlds
        self.fields: list[tuple] = []
        self.width = 0
        self.offsets: dict[Any, int] = {}
        self.steps: list[tuple] = []
        self.reference_abscissas: list[np.ndarray] = []
        self.indices: dict[tuple, int] = {}
        self.components = np.zeros(model.num_generalized_velocities, np.int32)
        self.strain_bases: dict[int, StrainBasisLayout] = {}
        self.add(0)
        self.add_field(None, "gravity", 3)
        edges = {edge.child: edge for edge in model.spec.connections}
        self.bases: dict[int, int] = {}
        self.backbone_paths: dict[int, _BackboneIntegrationPath] = {}
        self.anchors: dict[int, tuple[int, int]] = {}
        indices: Iterable[int] = range(len(model.link_layouts))
        target_index = None
        if target is not None:
            ancestors = []
            target_index = None if target.owner is None else model[target.owner].index
            index = target_index
            while index is not None:
                ancestors.append(index)
                index = model.link_layouts[index].parent_index
            indices = reversed(ancestors)
        for index in indices:
            link_layout = model.link_layouts[index]
            joint_layout = model.joint_layouts[index]
            joint = joint_layout.joint
            link = link_layout.link
            parent = (
                0
                if link_layout.parent_index is None
                else self.frame(edges[link].parent)
            )
            before = self.fixed(parent, joint.parent_xform)
            binding = (
                target.binding if target is not None and index == target_index else None
            )
            if binding == sm.FrameBinding.PARENT_ANCHOR:
                self.anchors[index] = before, before
                break
            after = before
            if joint.kind in ("planar", "free"):
                after = self.add(before, PLANAR if joint.kind == "planar" else FREE)
            elif joint.motions:
                # Adjacent pivots share a fixed transform. Preserve both outer
                # anchors, even when the first or last pivot is offset.
                previous = sm.Transform()
                for motion in joint.motions:
                    pivot = motion.parent_xform
                    if pivot != previous:
                        after = self.fixed(after, previous.inverse() @ pivot)
                    after = self.scalar_motion(after, motion)
                    previous = pivot
                after = self.fixed(after, previous.inverse())
            elif joint.axis is not None:
                after = self.scalar_motion(before, joint)
            self.anchors[index] = before, after
            if binding == sm.FrameBinding.CHILD_ANCHOR:
                break
            self.bases[index] = self.fixed(after, joint.child_xform.inverse())
            if binding == sm.FrameBinding.BASE:
                break
            choice = link_layout.spatial_discretization
            if choice is not None:
                self.backbone_paths[index] = _BackboneIntegrationPath.from_link(
                    link_layout, self.bases[index]
                )
                self.offsets[link] = self.width
                self.add_field(link, "length")
                self.add_field(link, "reference_strain", 6)
                layout = prepare_strain_basis(choice)
                if layout is not None:
                    self.strain_bases[self.offsets[link]] = layout
                    self.components[link_layout.v] = layout.components * layout.cells

    def scalar_motion(self, parent: int, motion: sm.JointSpec) -> int:
        """Bind one scalar increment in its local pivot frame.

        Args:
            parent: Incoming pivot node.
            motion: Standalone joint or member of a compound joint.

        Returns:
            Node after the motion, with pitch packed after the axis for screws.
        """
        layout = self.model._scalar_joint_layouts[motion]
        self.offsets[motion] = self.width
        self.add_field(motion, "axis", 3)
        if motion.pitch is not None:
            self.add_field(motion, "pitch")
        return self.add(
            parent,
            _SCALAR_KINDS[motion.kind],
            self.offsets[motion],
            layout.v.start,
            layout.v.stop,
        )

    def add_field(self, owner: Any, name: str, width: int = 1) -> None:
        """Register physical storage shared by all worlds.

        Args:
            owner: Physical entity or None for the model.
            name: Parameter selector.
            width: Scalars per world.

        Returns:
            None. Advance the packed row offset.
        """
        self.fields.append((self.model, owner, name))
        self.width += width

    def add(
        self,
        parent: int,
        kind: int = FIXED,
        field: int = 0,
        start: int = 0,
        stop: int = 0,
        *,
        is_variable_strain: bool = False,
        cells: int = 1,
        cell: int = 0,
        lower: float = 0.0,
        upper: float = 1.0,
        is_absolute_abscissa: bool = False,
        is_planar: bool = False,
        coordinate: Any = 1.0,
        transform: sm.Transform = sm.Transform(),
    ) -> int:
        """Intern a local motion and its incoming frame.

        Args:
            parent: Preceding pose index.
            kind: Joint, backbone or fixed motion.
            field: Physical field offset.
            start: First coordinate.
            stop: Exclusive coordinate limit.
            is_variable_strain: Whether strain varies within the cell and needs two samples.
            cells: Strain cells on this link.
            cell: Current strain cell.
            lower: Interval start as a link fraction.
            upper: Interval end as a link fraction.
            is_absolute_abscissa: Whether the endpoint is in meters.
            is_planar: Declared local xy strain support.
            coordinate: Shared or per-world endpoint.
            transform: Fixed relative pose.

        Returns:
            Index of the resulting world pose.
        """
        row = (
            parent,
            kind,
            field,
            start,
            stop,
            int(is_variable_strain),
            cells,
            cell,
            lower,
            upper,
            int(is_absolute_abscissa),
            int(is_planar),
            *transform.matrix.ravel(),
        )
        samples = np.atleast_1d(coordinate)
        if samples.shape not in ((1,), (self.num_worlds,)):
            raise ValueError("Incorrect number of frame rows")
        key = (row, tuple(samples))
        if key not in self.indices:
            self.indices[key] = len(self.steps)
            self.steps.append(row)
            self.reference_abscissas.append(
                np.broadcast_to(samples, (self.num_worlds,))
            )
        return self.indices[key]

    def fixed(self, parent: int, transform: sm.Transform) -> int:
        """Compose a rigid offset, eliding identity transforms.

        Args:
            parent: Preceding pose.
            transform: Relative pose.

        Returns:
            Index of the composed pose.
        """
        return (
            parent
            if transform == sm.Transform()
            else self.add(parent, transform=transform)
        )

    def frame(self, frame: sm.Frame, coordinate: Any = None) -> int:
        """Resolve the path to a single site in every world.

        Args:
            frame: Target or physical mount.
            coordinate: One column of a sample grid, if present.

        Returns:
            Node at the requested attachment.
        """
        binding = frame.binding
        if binding == sm.FrameBinding.CHORD:
            raise UnsupportedQueryError(
                "USD chord binding requires simulation geometry"
            )
        if frame.owner is None:
            return self.fixed(0, frame.local_transform)
        handle = self.model[frame.owner]
        if isinstance(handle, sm.Joint):
            node = self.anchors[handle.index][
                int(binding == sm.FrameBinding.CHILD_ANCHOR)
            ]
        else:
            link = handle.spec
            node = self.bases[handle.index]
            if binding != sm.FrameBinding.BASE:
                if link.length is None:
                    assert link.tip_transform is not None
                    node = self.fixed(node, link.tip_transform)
                else:
                    endpoint = (
                        coordinate if coordinate is not None else frame.coordinate
                    )
                    if (
                        coordinate is None
                        and self.frame_rows is not None
                        and np.size(endpoint) > 1
                    ):
                        endpoint = np.asarray(endpoint)[list(self.frame_rows)]
                    node = self.backbone(
                        handle.index,
                        1.0 if endpoint is None else endpoint,
                        binding == sm.FrameBinding.ABSCISSA,
                    )
        return self.fixed(node, frame.local_transform)

    def closure_nodes(self) -> dict[sm.Frame, int]:
        """Extend the mass traversal with compatible moving closure frames.

        Returns:
            Pose indices for shared evaluation. World anchors have constant
            poses and omitted moving frames use the independent evaluator.
        """
        nodes = {}
        for closure in self.model.spec.closures:
            for frame in (closure.first, closure.second):
                if frame.owner is None or frame in nodes:
                    continue
                # Varying endpoints disable shared polynomial samples across
                # the entire traversal. Keep those paths independent.
                if isinstance(frame.coordinate, tuple) and len(frame.coordinate) > 1:
                    continue
                if frame.binding == sm.FrameBinding.ABSCISSA:
                    link = self.model.link_layouts[self.model[frame.owner].index]
                    # Clipping at a distance can introduce a new entrance to
                    # a later cell and change the recursive elimination blocks.
                    if link.spatial_discretization.cells > 1:
                        continue
                nodes[frame] = self.frame(frame)
        return nodes

    def backbone(self, index: int, endpoint: Any, is_absolute_abscissa: bool) -> int:
        """Reuse complete increments and clip only the path to the requested frame.

        Args:
            index: Link traversal index.
            endpoint: One shared coordinate or one per world.
            is_absolute_abscissa: Use meters for the endpoint.

        Returns:
            Pose node of the requested frame.
        """
        link = self.model.link_layouts[index]
        gvs = link.spatial_discretization
        assert gvs is not None
        path = self.backbone_paths[index]
        bounds = path.boundaries
        if is_absolute_abscissa:
            # Length edits can move a sample across any interval. Shared
            # queries select the incoming pose for the last step at runtime.
            stop = len(path.cell_indices)
            complete = stop - 1 if self.metric_grid_start else 0
        else:
            complete = bisect_right(bounds, np.min(endpoint)) - 1
            stop = bisect_left(bounds, np.max(endpoint))

        first = min(complete, len(path.boundary_nodes) - 1)
        parent = path.boundary_nodes[first]
        width = gvs.num_coordinates // gvs.cells
        for i in range(first, stop):
            cell = path.cell_indices[i]
            start = link.v.start + cell * width
            parent = self.add(
                parent,
                BACKBONE,
                self.offsets[link.link],
                start,
                start + width,
                is_variable_strain=not gvs.is_constant,
                cells=gvs.cells,
                cell=cell,
                lower=bounds[i],
                upper=bounds[i + 1],
                is_absolute_abscissa=is_absolute_abscissa and i >= complete,
                is_planar=link.link.strain_plane == "xy",
                coordinate=1.0 if i < complete else endpoint,
            )
            if i < complete:
                path.boundary_nodes.append(parent)
        return parent

    def finish(
        self,
        targets: list[int],
        shape: tuple[int, ...] = (),
        *,
        sample_polynomials: bool = False,
    ) -> Traversal:
        """Freeze numeric tables for a backend binding.

        Args:
            targets: Selected nodes in output order.
            shape: Frame sample axes after the world axis.
            sample_polynomials: Reuse polynomial values at shared, fixed sites.

        Returns:
            Packed steps, field keys and requested output nodes.
        """
        steps = np.asarray(self.steps, float)
        reference_abscissas = np.stack(self.reference_abscissas, axis=1).astype(float)
        active_fields = set(steps[steps[:, KIND] == BACKBONE, FIELD])
        coefficients, offsets = pack_coefficients(
            layout
            for field, layout in self.strain_bases.items()
            if field in active_fields
        )
        samples = []
        sample_count = 0
        steps = np.pad(steps, ((0, 0), (0, 4)))
        steps[:, COEFFICIENT_START] = -1
        steps[:, SAMPLE_START] = -1
        shared = None
        if sample_polynomials and np.all(
            reference_abscissas == reference_abscissas[:1]
        ):
            shared = steps[:, IS_ABSOLUTE_ABSCISSA] == 0
        for field, layout in self.strain_bases.items():
            selected = (steps[:, KIND] == BACKBONE) & (steps[:, FIELD] == field)
            steps[selected, NORMALIZE] = layout.basis.normalize_rotation
            if isinstance(layout, PolynomialBasisLayout):
                steps[selected, DEGREE] = layout.basis.order
                steps[selected, COEFFICIENT_START] = offsets.get(layout.basis, -1)
                if shared is None or layout.basis.order == 0:
                    continue
                # Metric abscissas move when lengths change. Distinct per-world
                # endpoints also keep the recurrence to bound table storage.
                selected &= shared
            if np.any(selected):
                block = _sample_intervals(
                    layout, steps[selected], reference_abscissas[:, selected]
                )
                width = len(layout.components)
                steps[selected, SAMPLE_START] = (
                    sample_count + np.arange(np.sum(selected)) * width
                )
                sample_count += block.shape[1]
                samples.append(block)
        worlds = max((len(x) for x in samples), default=1)
        table = (
            np.concatenate(
                [np.broadcast_to(x, (worlds, *x.shape[1:])) for x in samples], axis=1
            )
            if samples
            else np.empty((1, 0, 3))
        )
        before, after = self.anchors.get(0, (0, 0))
        translations = (before,) if before else ()
        # A slide following a rotation in a compound root changes the lever
        # arm of that rotation. Only a direct root translation can be removed.
        if steps[after, PARENT] == before and steps[after, KIND] in (
            FREE,
            PLANAR,
            PRISMATIC,
        ):
            translations += (after,)
        return Traversal(
            tuple(self.fields),
            self.width,
            steps,
            reference_abscissas,
            np.array(targets, np.int32),
            shape,
            StrainBasisTable(self.components, coefficients, table),
            root_translations=translations,
        )


def _sample_intervals(
    layout: StrainBasisLayout, steps: np.ndarray, reference_abscissas: np.ndarray
) -> np.ndarray:
    """Tabulate strain modes at both Magnus samples and the material site.

    Args:
        layout: Column order and sampling rule for the selected link.
        steps: Intervals belonging to one link.
        reference_abscissas: Shared or per-world endpoints of the selected intervals.

    Returns:
        Unscaled values by world, interval column and sample slot.

    Raises:
        UnsupportedQueryError: If editable length determines the sample locations.
    """
    if steps[:, IS_ABSOLUTE_ABSCISSA].any():
        raise UnsupportedQueryError(
            "Custom strain modes require fractional frames. Use PolynomialBasis.interpolate for metric frames."
        )
    if np.all(reference_abscissas == reference_abscissas[:1]):
        reference_abscissas = reference_abscissas[:1]
    lower = steps[:, LOWER]
    span = np.clip(reference_abscissas, lower, steps[:, UPPER]) - lower
    fraction = lower[None, :, None] + span[..., None] * np.array(
        [0.5 - 3**0.5 / 6, 0.5 + 3**0.5 / 6, 1.0]
    )
    values = sample_strain_basis(layout, fraction, steps[None, :, CELL, None])
    return values.swapaxes(-1, -2).reshape(len(reference_abscissas), -1, 3)


def attachment_frame(frame: sm.Frame, frame_rows: tuple[int, ...] | None) -> sm.Frame:
    """Select a physical attachment before evaluating it as a frame query.

    Args:
        frame: One physical attachment in the original model order.
        frame_rows: Original rows of the current worlds, or None for all rows.

    Returns:
        The frame with local coordinates. Shared attachments need no selection.
    """
    coordinate = frame.coordinate
    if frame_rows is None or not isinstance(coordinate, tuple) or len(coordinate) == 1:
        return frame
    return replace(frame, coordinate=tuple(coordinate[i] for i in frame_rows))


def kinematics(
    model: sm.Model,
    num_worlds: int,
    target: sm.Frame,
    frame_rows: tuple[int, ...] | None = None,
    *,
    share_metric: bool = False,
) -> Traversal:
    """Build the pose and Jacobian traversal for a frame grid.

    Args:
        model: Owner of the selection.
        num_worlds: Local world count.
        target: One frame or a sample grid.
        frame_rows: Source rows of physical mounts after regrouping.
        share_metric: Use dynamic interval selection for native frame batches.

    Returns:
        One path per sample with common ancestors shared.
    """
    if not isinstance(target, sm.Frame):
        raise TypeError("Supply a target Frame")
    builder = Builder(model, num_worlds, frame_rows, target=target)
    grid = np.atleast_1d(target.coordinate if target.coordinate is not None else 1.0)
    columns = grid.reshape(grid.shape[0], -1).T
    if share_metric and target.binding == sm.FrameBinding.ABSCISSA and len(columns) > 1:
        link = model[target.owner].layout
        gvs = link.spatial_discretization
        # All potential intervals must use the same local mode indices.
        # Multiple spans retain the general clipped traversal.
        if (
            gvs is not None
            and not gvs.is_constant
            and link.quadrature is not None
            and len(link.quadrature.boundaries) == 2
            and np.any(columns != columns[:1])
        ):
            builder.metric_grid_start = len(builder.steps)
    nodes = [builder.frame(target, column) for column in columns]
    return replace(
        builder.finish(nodes, grid.shape[1:]),
        metric_grid_start=builder.metric_grid_start,
    )
