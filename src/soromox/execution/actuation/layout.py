"""Resolve material quadrature and scalar actuator channels at binding."""

from dataclasses import dataclass

import numpy as np

from ... import model as sm
from ...model.spatial_discretization import _COMPONENTS
from ..queries import UnsupportedQueryError


@dataclass(frozen=True)
class SpanLayout:
    """Normalized integration nodes and local strain basis of a routed span."""

    link: sm.LinkSpec
    q: slice
    v: slice
    nodes: np.ndarray
    mode_start: np.ndarray
    cell_basis: np.ndarray

    @property
    def basis(self) -> np.ndarray:
        """Expand the local modes for consumers operating on the entire link.

        Returns:
            Strain variations in full link coordinate order.
        """
        width = self.cell_basis.shape[1]
        basis = np.zeros((len(self.nodes), self.q.stop - self.q.start, 6))
        columns = self.mode_start[:, None] + np.arange(width)
        basis[np.arange(len(self.nodes))[:, None], columns] = self.cell_basis
        return basis


def _fraction(frame: sm.Frame) -> float:
    """Resolve one material endpoint.

    Args:
        frame: Fixed material attachment.

    Returns:
        Fraction of the reference link length.
    """
    if frame.binding == sm.FrameBinding.BASE:
        return 0.0
    if frame.binding == sm.FrameBinding.TIP:
        return 1.0
    if frame.binding == sm.FrameBinding.FRACTION and isinstance(
        frame.coordinate, float
    ):
        return frame.coordinate
    raise UnsupportedQueryError("Linear tendon spans require scalar material fractions")


def span_layout(model: sm.Model, span: sm.Span) -> SpanLayout:
    """Restrict the rod quadrature to the span and tabulate Legendre modes.

    Args:
        model: Physical and spatial layout.
        span: Frictionless prescribed linear span.

    Returns:
        Dimensionless weights, entrance distances, offsets, slopes and basis.
    """
    link = span.start.owner
    layout = model[link].layout
    grid, choice = layout.quadrature, layout.spatial_discretization
    start, end = _fraction(span.start), _fraction(span.end)
    direction = np.sign(end - start)
    profile = span.routing.profile
    y, z = profile.intercept_yz
    dy, dz = profile.slope_yz
    # Locate each node once, even for a span crossing many cell boundaries.
    fractions = np.asarray(grid.fractions)
    boundaries = np.asarray(grid.boundaries)
    intervals = np.searchsorted(boundaries, fractions, side="right") - 1
    left, right = boundaries[intervals], boundaries[intervals + 1]
    lower = np.maximum(left, min(start, end))
    upper = np.minimum(right, max(start, end))
    active = upper > lower
    scale = (upper[active] - lower[active]) / (right[active] - left[active])
    samples = lower[active] + (fractions[active] - left[active]) * scale
    weights = np.asarray(grid.weights)[active] * scale
    # With a constant material offset and constant strain, every quadrature
    # point in a cell has exactly the same tangent and virtual work.
    if (
        dy == dz == 0
        and (choice.basis is None or choice.basis.order == 0)
        and samples.size
    ):
        cells = (samples * choice.cells).astype(np.int32)
        starts = np.r_[0, np.flatnonzero(np.diff(cells)) + 1]
        weights = np.add.reduceat(weights, starts)
        samples = samples[starts]
    nodes = np.empty((len(samples), 7))
    nodes[:, 0] = weights
    nodes[:, 1] = abs(samples - start)
    nodes[:, 2:] = (y, z, dy, dz, direction)
    width = choice.num_coordinates // choice.cells
    cells = (samples * choice.cells).astype(np.int32)
    modes = np.zeros((len(samples), width, 6))
    if choice.basis:
        order = choice.basis.order
        values = np.polynomial.legendre.legvander(
            2 * (samples * choice.cells - cells) - 1, order
        )
        components = choice.basis.strain_components
        for index, component in enumerate(components):
            first = index * (order + 1)
            modes[:, first : first + order + 1, _COMPONENTS.index(component)] = values
    return SpanLayout(link, layout.q, layout.v, nodes, cells * width, modes)


# Integer columns in effort order. A negative index denotes an absent field.
JOINT_Q, JOINT_V, GEAR_INDEX, FILTER_INDEX, NODE_START, NODE_STOP = range(6)
# Integer columns in quadrature order.
CHANNEL, LINK_INDEX, Q_START, V_START, NUM_MODES = range(5)


@dataclass(frozen=True, slots=True)
class ActuationLayout:
    """Static projection tables shared by JAX and Warp.

    Channel rows own contiguous ranges of quadrature nodes. Each node stores
    only the modes of its cell. Inputs retain their original parameter keys so
    a change in world sharing or a new command requires no layout rebuild.
    """

    channels: np.ndarray
    """Joint, filter and quadrature indices in effort order."""
    projection_channels: np.ndarray
    """First channel with the same geometric projection for each effort."""
    limits: np.ndarray
    """Lower and upper command bounds followed by effort bounds."""
    node_indices: np.ndarray
    """Channel, link and strain slices in quadrature order."""
    nodes: np.ndarray
    """Weight, distance fraction, two offsets, two slopes and direction."""
    basis: np.ndarray
    """Strain basis of shape (nodes, maximum cell width, 6)."""
    gear_keys: tuple[tuple, ...]
    time_constant_keys: tuple[tuple, ...]
    length_keys: tuple[tuple, ...]
    reference_strain_keys: tuple[tuple, ...]
    command_keys: tuple[tuple, ...]


def actuation_layout(model: sm.Model) -> ActuationLayout:
    """Resolve each transmission once, preserving declaration order.

    Args:
        model: Supported mechanism and spatial discretization.

    Returns:
        Channel tables with independent configuration and velocity indices.
    """
    channels = np.full((model.num_efforts, 6), -1, dtype=np.int32)
    limits = np.empty((model.num_efforts, 4))
    projection_channels = np.arange(model.num_efforts, dtype=np.int32)
    routes: dict[sm.Route, int] = {}
    links: dict[sm.LinkSpec, int] = {}
    gears = []
    filters = []
    node_indices = []
    nodes = []
    modes = []
    num_nodes = 0
    for channel, drive in enumerate(model.spec.actuators):
        target = drive.transmission
        is_tendon = isinstance(target, sm.Tendon)
        bounds = (0.0 if is_tendon else -np.inf, np.inf)
        limits[channel] = (
            *(drive.command_ranges or (bounds,))[0],
            *(drive.effort_ranges or (bounds,))[0],
        )
        if drive.command_filter:
            channels[channel, FILTER_INDEX] = model[drive].actuator_state.start
            filters.append((model, drive, "time_constant"))
        if isinstance(target, sm.JointEffort):
            joint = model[target.joint].layout
            channels[channel, :3] = (joint.q.start, joint.v.start, len(gears))
            gears.append((model, drive, "gear"))
            continue
        # Identical tendon geometry can share quadrature even when command
        # limits, filter parameters and actuator states differ.
        source = routes.setdefault(target.route, channel)
        if source != channel:
            projection_channels[channel] = source
            channels[channel, NODE_START:] = channels[source, NODE_START:]
            continue
        channels[channel, NODE_START] = num_nodes
        for span in target.route.elements:
            plan = span_layout(model, span)
            link_index = links.setdefault(plan.link, len(links))
            width = plan.cell_basis.shape[1]
            count = len(plan.nodes)
            indices = np.empty((count, 5), dtype=np.int32)
            indices[:] = (channel, link_index, plan.q.start, plan.v.start, width)
            indices[:, Q_START] += plan.mode_start
            indices[:, V_START] += plan.mode_start
            modes.append(plan.cell_basis)
            node_indices.append(indices)
            nodes.append(plan.nodes)
            num_nodes += count
        channels[channel, NODE_STOP] = num_nodes

    basis = np.zeros((num_nodes, max((a.shape[1] for a in modes), default=0), 6))
    first_node = 0
    for block in modes:
        basis[first_node : first_node + len(block), : block.shape[1]] = block
        first_node += len(block)
    return ActuationLayout(
        channels,
        projection_channels,
        limits,
        np.concatenate(node_indices) if node_indices else np.empty((0, 5), np.int32),
        np.concatenate(nodes) if nodes else np.empty((0, 7)),
        basis,
        tuple(gears),
        tuple(filters),
        tuple((model, link, "length") for link in links),
        tuple((model, link, "reference_strain") for link in links),
        tuple((model, drive, "u") for drive in model.spec.actuators),
    )


def unsupported(model: sm.Model) -> str | None:
    """Validate all channels before dispatch.

    Args:
        model: Model containing the actuators.

    Returns:
        First missing capability, or None.
    """
    for drive in model.spec.actuators:
        target = drive.transmission
        if not isinstance(drive.model, sm.DirectEffort):
            return f"{drive.name} requires an unsupported actuator model"
        if isinstance(target, sm.JointEffort):
            continue
        if (
            not isinstance(target, sm.Tendon)
            or not isinstance(target.route, sm.Route)
            or target.route.has_friction
        ):
            return f"{drive.name} requires an unsupported transmission"
        for span in target.route.elements:
            if not (
                isinstance(span, sm.Span)
                and isinstance(span.routing, sm.routing.PrescribedPath)
                and hasattr(span.routing.profile, "slope_yz")
            ):
                return f"{drive.name} requires linear prescribed tendon spans"
            _fraction(span.start)
            _fraction(span.end)
    return None
