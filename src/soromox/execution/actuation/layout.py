"""Resolve material quadrature and scalar actuator channels at binding."""

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from ... import model as sm
from ..mechanics.strain_basis import cell_strain_map
from ..queries import UnsupportedQueryError


@dataclass(frozen=True)
class SpanLayout:
    """Normalized integration nodes and local strain basis of a routed span."""

    link: sm.LinkSpec
    q: slice
    v: slice
    link_fractions: np.ndarray
    """Sample positions as fractions of the reference link length from its base."""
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


def _link_fraction(frame: sm.Frame) -> float:
    """Locate a span anchor along its link.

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
    raise UnsupportedQueryError("Prescribed spans require scalar link fractions")


def span_outlet_length_period(span: sm.Span) -> float | None:
    """Determine which link length edits keep the prescribed outlet fixed.

    Args:
        span: A directed prescribed span on one link.

    Returns:
        Link length per full turn for a fixed pitch, zero for a sloping
        line which requires the original length, or None for a free length.
    """
    profile = span.routing.profile
    pitch = getattr(profile, "pitch", None)
    if pitch is not None:
        return abs(pitch / (_link_fraction(span.end) - _link_fraction(span.start)))
    if any(getattr(profile, "slope_yz", ())):
        return 0.0
    return None


def span_outlet_checks(model: sm.Model) -> tuple:
    """Collect distinct outlet restrictions at binding time.

    Args:
        model: Mechanism with supported transmission routes.

    Returns:
        Link and period pairs in declaration order.
    """
    checks = {}
    for drive in model.spec.actuators:
        for target in drive.transmissions:
            if isinstance(target, sm.FixedRatioTransmission):
                continue
            for span in target.route.elements:
                if isinstance(span, sm.Span) and isinstance(
                    span.routing, sm.routing.PrescribedPath
                ):
                    period = span_outlet_length_period(span)
                    if period is not None:
                        checks[span.start.owner, period] = None
    return tuple(checks)


def span_layout(
    model: sm.Model, span: sm.Span, *, geometry: bool = False
) -> SpanLayout:
    """Restrict rod quadrature to the span and tabulate its strain basis.

    Args:
        model: Physical and spatial layout.
        span: Frictionless prescribed span.
        geometry: Include endpoints and preserve the full sample grid.

    Returns:
        Dimensionless weights, entrance distances, offsets, slopes and basis.
    """
    link = span.start.owner
    layout = model[link].layout
    grid, choice = layout.quadrature, layout.spatial_discretization
    start, end = _link_fraction(span.start), _link_fraction(span.end)
    direction = np.sign(end - start)
    profile = span.routing.profile
    quadrature_fractions = np.asarray(grid.fractions)
    boundaries = np.asarray(grid.boundaries)
    intervals = np.searchsorted(boundaries, quadrature_fractions, side="right") - 1
    left, right = boundaries[intervals], boundaries[intervals + 1]
    knots = getattr(profile, "knots", (0.0, *getattr(profile, "breakpoints", ()), 1.0))
    blocks = []
    locations = []
    for index, (a, b) in enumerate(zip(knots[:-1], knots[1:], strict=True)):
        entrance = start + a * (end - start)
        exit_fraction = start + b * (end - start)
        lower = np.maximum(left, min(entrance, exit_fraction))
        upper = np.minimum(right, max(entrance, exit_fraction))
        active = upper > lower
        scale = (upper[active] - lower[active]) / (right[active] - left[active])
        samples = lower[active] + (quadrature_fractions[active] - left[active]) * scale
        weights = np.asarray(grid.weights)[active] * scale
        if geometry:
            if direction < 0:
                samples = samples[::-1]
            samples = np.r_[entrance, samples, exit_fraction]
            weights = np.zeros_like(samples)
        elif (
            hasattr(profile, "slope_yz")
            and not any(profile.slope_yz)
            and choice.is_constant
            and samples.size
        ):
            cells = (samples * choice.cells).astype(np.int32)
            starts = np.r_[0, np.flatnonzero(np.diff(cells)) + 1]
            weights = np.add.reduceat(weights, starts)
            samples = samples[starts]
        block = np.zeros((len(samples), 8))
        block[:, 0] = weights
        block[:, 1] = abs(samples - entrance)
        block[:, 6] = direction
        if isinstance(profile, sm.routing.CustomProfile):
            for node, fraction in zip(
                block, (samples - start) / (end - start), strict=True
            ):
                offset, slope = profile.sample(float(fraction))
                node[2:4] = offset
                node[4:6] = np.asarray(slope) / abs(end - start)
            block[:, 7] = 1
        elif getattr(profile, "turns", None) is not None:
            frequency = 2 * np.pi * profile.turns / abs(end - start)
            angle = profile.phase + frequency * block[:, 1]
            block[:, 2] = profile.radius * np.cos(angle)
            block[:, 3] = profile.radius * np.sin(angle)
            block[:, 4] = -block[:, 3] * frequency
            block[:, 5] = block[:, 2] * frequency
            block[:, 7] = 1
        elif hasattr(profile, "knots"):
            initial = np.asarray(profile.offsets_yz[index])
            slope = (profile.offsets_yz[index + 1] - initial) / abs(
                exit_fraction - entrance
            )
            block[:, 2:4] = initial + block[:, 1, None] * slope
            block[:, 4:6] = slope
            block[:, 7] = 1
        elif hasattr(profile, "pitch"):
            block[:, 2:5] = (profile.radius, profile.phase, 2 * np.pi / profile.pitch)
            block[:, 7] = 2
        else:
            block[:, 2:6] = (*profile.intercept_yz, *profile.slope_yz)
        blocks.append(block)
        locations.append(samples)
    samples = np.concatenate(locations)
    nodes = np.concatenate(blocks)
    starts, modes = cell_strain_map(choice, samples)
    return SpanLayout(link, layout.q, layout.v, samples, nodes, starts, modes)


@lru_cache(maxsize=64)
def custom_spans(model: sm.Model) -> dict[sm.Span, tuple]:
    """Assign one editable sample field to each distinct custom span.

    Args:
        model: Built transmission topology.

    Returns:
        Parameter keys shared by drives using the same span.
    """
    fields = {}
    for drive in model.spec.actuators:
        for target in drive.transmissions:
            route = getattr(target, "route", None)
            if not isinstance(route, sm.Route):
                continue
            for span in route.elements:
                profile = getattr(getattr(span, "routing", None), "profile", None)
                if (
                    isinstance(profile, sm.routing.CustomProfile)
                    and profile.evaluate is not None
                ):
                    fields.setdefault(
                        span, (model, drive, f"route_samples_{len(fields)}")
                    )
    return fields


def profile_samples(
    model: sm.Model, span: sm.Span, profile: sm.routing.CustomProfile
) -> np.ndarray:
    """Sample a replacement on the original quadrature and drawing grids.

    Args:
        model: Spatial layout of the mechanism.
        span: Authored custom span.
        profile: New offset and slope evaluator.

    Returns:
        Quadrature samples followed by drawing samples, each with four components.

    Raises:
        ValueError: If the edit changes the partition or attachments.
    """
    original = span.routing.profile
    if not isinstance(profile, sm.routing.CustomProfile) or (
        profile.start_yz,
        profile.end_yz,
        profile.breakpoints,
    ) != (original.start_yz, original.end_yz, original.breakpoints):
        raise ValueError("Keep the original profile endpoints and breakpoints")
    edited = replace(span, routing=sm.routing.PrescribedPath(profile=profile))
    return np.concatenate(
        [
            span_layout(model, edited, geometry=draw).nodes[:, 2:6]
            for draw in (False, True)
        ]
    )


# Integer columns in effort order. A negative index denotes an absent field.
COORDINATE_Q, COORDINATE_V, GEAR_INDEX, FILTER_INDEX, NODE_START, NODE_STOP = range(6)
# Integer columns in quadrature order.
CHANNEL, LINK_INDEX, Q_START, V_START, NUM_MODES, NORMALIZE = range(6)


@dataclass(frozen=True, slots=True)
class ActuationLayout:
    """Static projection tables shared by JAX and Warp.

    Channel rows own contiguous ranges of quadrature nodes. Each node stores
    only the modes of its cell. Inputs retain their original parameter keys so
    a change in world sharing or a new command requires no layout rebuild.
    """

    channels: np.ndarray
    """Coordinate, filter and quadrature indices in effort order."""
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
    fixed_ratios: tuple[tuple[int, int, int, float], ...]
    """Channel, position column, velocity column and signed ratio."""
    coordinate_offsets: tuple[tuple[int, float], ...]
    """Channel and constant displacement in output units."""
    chords: tuple[tuple[int, sm.Frame, sm.Frame], ...]
    scales: tuple[tuple[int, tuple | None, float], ...]
    custom_profiles: tuple[tuple[slice, tuple], ...]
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
    profiles = []
    custom = custom_spans(model)
    fixed_ratios, coordinate_offsets, chords, scales = [], [], [], []
    outputs = ((d, t) for d in model.spec.actuators for t in d.transmissions)
    for channel, (drive, target) in enumerate(outputs):
        is_tendon = isinstance(target, sm.ThreadlikeTransmission)
        bounds = (0.0 if is_tendon else -np.inf, np.inf)
        limits[channel] = (
            *(drive.command_ranges or (bounds,))[0],
            *(drive.effort_ranges or (bounds,))[0],
        )
        if drive.command_filter:
            channels[channel, FILTER_INDEX] = model[drive].actuator_state.start
            filters.append((model, drive, "time_constant"))
        if isinstance(target, sm.FixedRatioTransmission):
            if target.offset:
                coordinate_offsets.append((channel, target.offset))
            for selector, coefficient in zip(
                target.coordinates, target.coefficients, strict=True
            ):
                coordinate = model[selector]
                if len(target.coordinates) == 1 and len(drive.transmissions) == 1:
                    channels[channel, :3] = (
                        coordinate.q.start,
                        coordinate.v.start,
                        len(gears),
                    )
                    gears.append((model, drive, "gear"))
                else:
                    fixed_ratios.append(
                        (channel, coordinate.q.start, coordinate.v.start, coefficient)
                    )
            continue
        if not isinstance(target, sm.Tendon):
            area = (
                (model, drive, "area")
                if isinstance(target, sm.Chamber) and len(drive.transmissions) == 1
                else None
            )
            scales.append((channel, area, -target.coordinate_scale))
        previous = None
        for item in target.route.elements:
            if isinstance(item, sm.Guide):
                if isinstance(previous, sm.Guide):
                    chords.append((channel, previous.frame, item.frame))
            elif isinstance(item.routing, sm.routing.ShortestPath):
                if item.routing.constraint is not None:
                    raise UnsupportedQueryError(
                        "Constrained shortest path routing requires a channel solver"
                    )
                chords.append((channel, item.start, item.end))
            previous = item
        # Identical tendon geometry can share quadrature even when command
        # limits, filter parameters and actuator states differ.
        source = routes.setdefault(target.route, channel)
        if source != channel:
            projection_channels[channel] = source
            channels[channel, NODE_START:] = channels[source, NODE_START:]
            continue
        channels[channel, NODE_START] = num_nodes
        for span in target.route.elements:
            if isinstance(span, sm.Guide) or isinstance(
                span.routing, sm.routing.ShortestPath
            ):
                continue
            span_samples = span_layout(model, span)
            link_index = links.setdefault(span_samples.link, len(links))
            width = span_samples.cell_basis.shape[1]
            count = len(span_samples.nodes)
            if span in custom:
                profiles.append((slice(num_nodes, num_nodes + count), custom[span]))
            indices = np.empty((count, 6), dtype=np.int32)
            indices[:] = (
                channel,
                link_index,
                span_samples.q.start,
                span_samples.v.start,
                width,
                model[
                    span_samples.link
                ].layout.spatial_discretization.normalize_rotation,
            )
            indices[:, Q_START] += span_samples.mode_start
            indices[:, V_START] += span_samples.mode_start
            modes.append(span_samples.cell_basis)
            node_indices.append(indices)
            nodes.append(span_samples.nodes)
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
        np.concatenate(node_indices) if node_indices else np.empty((0, 6), np.int32),
        np.concatenate(nodes) if nodes else np.empty((0, 8)),
        basis,
        tuple(fixed_ratios),
        tuple(coordinate_offsets),
        tuple(chords),
        tuple(scales),
        tuple(profiles),
        tuple(gears),
        tuple(filters),
        tuple((model, link, "length") for link in links),
        tuple((model, link, "reference_strain") for link in links),
        tuple((model, drive, "u") for drive in model.spec.actuators),
    )


def unsupported(model: sm.Model, name: str = "state_derivative") -> str | None:
    """Validate all channels before dispatch.

    Args:
        model: Model containing the actuators.
        name: Requested operation.

    Returns:
        First missing capability, or None.
    """
    measuring = name in (
        "route_geometry",
        "actuation_matrix",
        "transmission_coordinates",
        "transmission_rates",
    )
    for drive in model.spec.actuators:
        if not measuring and not isinstance(drive.model, sm.DirectEffort):
            return f"{drive.name} requires an unsupported actuator model"
        for target in drive.transmissions:
            if isinstance(target, sm.FixedRatioTransmission):
                continue
            if not isinstance(target.route, sm.Route) or target.route.has_friction:
                return f"{drive.name} requires an unsupported transmission"
            for span in target.route.elements:
                if isinstance(span, sm.Guide):
                    continue
                if not isinstance(span, sm.Span):
                    return f"{drive.name} requires a winding model"
                if (
                    isinstance(span.routing, sm.routing.ShortestPath)
                    and span.routing.constraint is not None
                ):
                    return f"{drive.name} requires a channel solver for constrained shortest path routing"
                if isinstance(span.routing, sm.routing.PrescribedPath):
                    if (
                        isinstance(span.routing.profile, sm.routing.CustomProfile)
                        and span.routing.profile.evaluate is None
                    ):
                        return f"{drive.name} needs a registered profile evaluator"
                    _link_fraction(span.start)
                    _link_fraction(span.end)
    return None
