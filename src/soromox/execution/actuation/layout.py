"""Resolve material quadrature and scalar actuator channels at binding."""

from dataclasses import dataclass
from typing import Any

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
    nodes: Any
    basis: Any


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
    layout = next(x for x in model.link_layouts if x.link is link)
    grid, choice = layout.quadrature, layout.spatial_discretization
    start, end = _fraction(span.start), _fraction(span.end)
    direction = np.sign(end - start)
    profile = span.routing.profile
    y, z = profile.intercept_yz
    dy, dz = profile.slope_yz
    nodes, modes = [], []
    for a, b in zip(grid.boundaries, grid.boundaries[1:]):
        lo, hi = max(a, min(start, end)), min(b, max(start, end))
        if hi <= lo:
            continue
        for f, w in zip(grid.fractions, grid.weights, strict=True):
            if not a < f < b:
                continue
            t = lo + (f - a) * (hi - lo) / (b - a)
            nodes.append(
                (w * (hi - lo) / (b - a), abs(t - start), y, z, dy, dz, direction)
            )
            basis = np.zeros((layout.q.stop - layout.q.start, 6))
            if choice.basis:
                cell = int(t * choice.cells)
                order = choice.basis.order
                values = np.polynomial.legendre.legvander(
                    2 * (t * choice.cells - cell) - 1, order
                )[0]
                components = choice.basis.strain_components
                for i, component in enumerate(components):
                    j = (cell * len(components) + i) * (order + 1)
                    basis[j : j + order + 1, _COMPONENTS.index(component)] = values
            modes.append(basis)
    return SpanLayout(link, layout.q, layout.v, np.array(nodes), np.array(modes))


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
