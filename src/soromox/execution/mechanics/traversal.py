"""Lower serial connectivity and material frames to shared SE(3) increments."""

from dataclasses import dataclass
from typing import Any

import numpy as np

from ... import model as sm
from ..queries import UnsupportedQueryError

# Scalar columns of a step. Basis offsets follow the fixed pose.
(
    PARENT,
    KIND,
    FIELD,
    START,
    STOP,
    VARIABLE,
    CELLS,
    CELL,
    LOWER,
    UPPER,
    METRIC,
    IS_PLANAR,
    POSE,
) = range(13)
MODES = POSE + 16
NORMALIZE = MODES + 1
DEGREE = NORMALIZE + 1
SAMPLE_START = DEGREE + 1
# Columns in each sampled mode row.
LEFT, RIGHT, END = range(3)
FIXED, REVOLUTE, PRISMATIC, BACKBONE, PLANAR, FREE = range(6)


@dataclass
class Traversal:
    """Parent ordered increments and the nodes selected by one query.

    Node zero is the identity. Coordinates are stored separately because a
    material attachment can occupy a different position in each world.
    """

    fields: tuple
    width: int
    steps: np.ndarray
    coordinates: np.ndarray
    components: np.ndarray
    targets: np.ndarray
    sample_shape: tuple[int, ...]
    max_degree: int
    legendre_coefficients: np.ndarray
    basis_samples: np.ndarray
    normalized: bool


class Builder:
    """Share common ancestors across sampled frames and inertias."""

    def __init__(self, model: sm.Model, num_worlds: int) -> None:
        """Resolve field offsets in traversal order.

        Args:
            model: Built serial model.
            num_worlds: Number of worlds in this group.

        Returns:
            None. Initialize the identity node and physical fields.
        """
        self.model = model
        self.num_worlds = num_worlds
        self.fields: list[tuple] = []
        self.width = 0
        self.offsets: dict[Any, int] = {}
        self.steps: list[tuple] = []
        self.coordinates: list[np.ndarray] = []
        self.indices: dict[tuple, int] = {}
        self.components = np.zeros(model.num_generalized_velocities, np.int32)
        self.strain_bases: dict[int, sm.StrainBasis] = {}
        self.add(0)
        self.add_field(None, "gravity", 3)
        self.edges = {edge.child: edge for edge in model.spec.connections}
        self.bases = []
        self.anchors = []
        for link_layout, joint_layout in zip(
            model.link_layouts, model.joint_layouts, strict=True
        ):
            joint = joint_layout.joint
            link = link_layout.link
            parent = (
                0
                if link_layout.parent_index is None
                else self.frame(self.edges[link].parent)
            )
            before = self.fixed(parent, joint.parent_xform)
            after = before
            if joint.kind in ("planar", "free"):
                after = self.add(before, PLANAR if joint.kind == "planar" else FREE)
            elif joint.kind != "fixed":
                self.offsets[joint] = self.width
                self.add_field(joint, "axis", 3)
                kind = REVOLUTE if joint.kind == "revolute" else PRISMATIC
                after = self.add(
                    before,
                    kind,
                    self.offsets[joint],
                    joint_layout.v.start,
                    joint_layout.v.stop,
                )
            self.anchors.append((before, after))
            self.bases.append(self.fixed(after, joint.child_xform.inverse()))
            choice = link_layout.spatial_discretization
            if choice is not None:
                self.offsets[link] = self.width
                self.add_field(link, "length")
                self.add_field(link, "reference_strain", 6)
                if choice.basis is not None:
                    self.strain_bases[self.offsets[link]] = choice.basis
                    self.components[link_layout.v] = [
                        axis for axis, _ in choice.basis.columns
                    ] * choice.cells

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
        variable: bool = False,
        cells: int = 1,
        cell: int = 0,
        lower: float = 0.0,
        upper: float = 1.0,
        metric: bool = False,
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
            variable: Whether strain needs two integration samples.
            cells: Strain cells on this link.
            cell: Current strain cell.
            lower: Interval start as a link fraction.
            upper: Interval end as a link fraction.
            metric: Whether the endpoint is in meters.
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
            int(variable),
            cells,
            cell,
            lower,
            upper,
            int(metric),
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
            self.coordinates.append(np.broadcast_to(samples, (self.num_worlds,)))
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
                    node = self.backbone(
                        node,
                        handle.index,
                        1.0 if endpoint is None else endpoint,
                        binding == sm.FrameBinding.ABSCISSA,
                    )
        return self.fixed(node, frame.local_transform)

    def backbone(self, parent: int, index: int, endpoint: Any, metric: bool) -> int:
        """Split an integration path at cell and quadrature boundaries.

        Args:
            parent: Link entrance.
            index: Link traversal index.
            endpoint: Requested coordinate.
            metric: Use meters for the endpoint.

        Returns:
            Pose node after the last clipped interval.
        """
        link = self.model.link_layouts[index]
        gvs = link.spatial_discretization
        assert gvs is not None and link.quadrature is not None
        variable = not gvs.is_constant
        width = gvs.num_coordinates // gvs.cells
        boundaries = (
            link.quadrature.boundaries if variable else np.linspace(0, 1, gvs.cells + 1)
        )
        for left, right in zip(boundaries[:-1], boundaries[1:], strict=True):
            cell = int((left + right) * 0.5 * gvs.cells)
            start = link.v.start + cell * width
            # Refine variable strain transport independently of mass weights.
            points = np.linspace(
                left, right, (gvs.quadrature.points if variable else 1) + 1
            )
            for lo, hi in zip(points[:-1], points[1:], strict=True):
                if not metric and np.max(endpoint) <= lo:
                    return parent
                end = 1.0 if not metric and np.min(endpoint) >= hi else endpoint
                parent = self.add(
                    parent,
                    BACKBONE,
                    self.offsets[link.link],
                    start,
                    start + width,
                    variable=variable,
                    cells=gvs.cells,
                    cell=cell,
                    lower=lo,
                    upper=hi,
                    metric=metric,
                    is_planar=link.link.strain_plane == "xy",
                    coordinate=end,
                )
        return parent

    def finish(self, targets: list[int], shape: tuple[int, ...] = ()) -> Traversal:
        """Freeze numeric tables for a backend binding.

        Args:
            targets: Selected nodes in output order.
            shape: Frame sample axes after the world axis.

        Returns:
            Packed steps, field keys and requested output nodes.
        """
        steps = np.asarray(self.steps, float)
        coordinates = np.stack(self.coordinates, axis=1).astype(float)
        rows = []
        offsets = {}
        samples = []
        sample_count = 0
        max_degree = max(
            (
                b.order
                for b in self.strain_bases.values()
                if type(b) in (sm.LegendreBasis, sm.PolynomialBasis)
            ),
            default=0,
        )
        steps = np.pad(steps, ((0, 0), (0, 4)))
        steps[:, MODES] = -1
        steps[:, SAMPLE_START] = -1
        for field, basis in self.strain_bases.items():
            selected = (steps[:, KIND] == BACKBONE) & (steps[:, FIELD] == field)
            steps[selected, NORMALIZE] = basis.normalize_rotation
            if type(basis) not in (sm.LegendreBasis, sm.PolynomialBasis):
                if not np.any(selected):
                    continue
                block = _sample_intervals(
                    basis, steps[selected], coordinates[:, selected]
                )
                width = len(basis.columns)
                steps[selected, SAMPLE_START] = (
                    sample_count + np.arange(np.sum(selected)) * width
                )
                sample_count += block.shape[1]
                samples.append(block)
                continue
            steps[selected, DEGREE] = basis.order
            if (
                type(basis) is sm.LegendreBasis
                and min(basis.mode_counts) == basis.num_modes
            ):
                continue
            if basis not in offsets:
                coefficients = (
                    np.eye(basis.num_modes)
                    if type(basis) is sm.LegendreBasis
                    else np.asarray(basis.coefficients)
                )
                offsets[basis] = len(rows)
                matrix = np.pad(coefficients, ((0, 0), (0, max_degree - basis.order)))
                rows.extend(matrix[j] for _, j in basis.columns)
            steps[selected, MODES] = offsets[basis]
        worlds = max((len(x) for x in samples), default=1)
        table = (
            np.concatenate(
                [np.broadcast_to(x, (worlds, *x.shape[1:])) for x in samples], axis=1
            )
            if samples
            else np.empty((1, 0, 3))
        )
        return Traversal(
            tuple(self.fields),
            self.width,
            steps,
            coordinates,
            self.components,
            np.array(targets, np.int32),
            shape,
            max_degree,
            np.asarray(rows, dtype=float).reshape(-1, max_degree + 1),
            table,
            any(b.normalize_rotation for b in self.strain_bases.values()),
        )


def _sample_intervals(
    basis: sm.StrainBasis, steps: np.ndarray, coordinates: np.ndarray
) -> np.ndarray:
    """Tabulate custom modes at both Magnus samples and the material site.

    Args:
        basis: User-defined family with its own sampling rule.
        steps: Intervals belonging to one link.
        coordinates: Shared or per-world endpoints of the selected intervals.

    Returns:
        Unscaled values by world, interval column and sample slot.

    Raises:
        UnsupportedQueryError: If editable length determines the sample locations.
    """
    if steps[:, METRIC].any():
        raise UnsupportedQueryError(
            "Custom strain modes require fractional frames. Use PolynomialBasis.interpolate for metric frames."
        )
    if np.all(coordinates == coordinates[:1]):
        coordinates = coordinates[:1]
    lower = steps[:, LOWER]
    span = np.clip(coordinates, lower, steps[:, UPPER]) - lower
    fraction = lower[None, :, None] + span[..., None] * np.array(
        [0.5 - 3**0.5 / 6, 0.5 + 3**0.5 / 6, 1.0]
    )
    local = (
        2 * (fraction * steps[None, :, CELLS, None] - steps[None, :, CELL, None]) - 1
    )
    values = basis.tabulate(local)
    columns = [mode for _, mode in basis.columns]
    return values[..., columns].swapaxes(-1, -2).reshape(len(coordinates), -1, 3)


def kinematics(model: sm.Model, num_worlds: int, target: sm.Frame) -> Traversal:
    """Build the pose and Jacobian traversal for a frame grid.

    Args:
        model: Owner of the selection.
        num_worlds: Local world count.
        target: One frame or a sample grid.

    Returns:
        One path per sample with common ancestors shared.
    """
    if not isinstance(target, sm.Frame):
        raise TypeError("Supply a target Frame")
    builder = Builder(model, num_worlds)
    grid = np.atleast_1d(target.coordinate if target.coordinate is not None else 1.0)
    nodes = [
        builder.frame(target, column) for column in grid.reshape(grid.shape[0], -1).T
    ]
    return builder.finish(nodes, grid.shape[1:])
