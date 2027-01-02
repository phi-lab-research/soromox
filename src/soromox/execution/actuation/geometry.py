"""Material samples for rendering and transmission inspection."""

from collections.abc import Mapping
from functools import lru_cache
from typing import Any

from ...model import Model, Span, routing
from ..arrays import Parameters, State
from ..queries import ErrorPolicy, Query, UnsupportedQueryError
from .layout import SpanLayout, custom_spans, span_layout, span_outlet_length_period


@lru_cache(maxsize=64)
def _span_samples(model: Model, span: Span) -> SpanLayout:
    """Resolve profile offsets on the mechanical grid.

    Args:
        model: Mechanism and spatial discretization.
        span: Material route.

    Returns:
        Host samples with corners and both anchors.
    """
    return span_layout(model, span, geometry=True)


class RouteGeometry(Query):
    """Sample a physical span on the runtime device."""

    def __call__(
        self,
        params: Parameters,
        state: State,
        span: Span | Mapping[Model, Span],
        *,
        errors: ErrorPolicy = "raise",
    ) -> Any:
        """Transform material offsets or chord endpoints to world positions.

        Args:
            params: Physical inputs.
            state: Current pose.
            span: Authored span.
            errors: Raise or return device status.

        Returns:
            World positions in entrance order and optional diagnostics.

        Raises:
            ValueError: For an invalid error policy or model selection.
        """
        run = self.runtime
        if errors not in ("raise", "return"):
            raise ValueError("Unknown error policy")
        if params.runtime is not run or state.runtime is not run:
            raise ValueError("Expected parameters and state from this runtime")
        if len(run.groups) != 1:
            if not isinstance(span, Mapping) or span.keys() != run.groups.keys():
                raise ValueError("Supply one span per model")
            points = {}
            status = run.status()
            groups = run._ops.groups
            if not hasattr(run._workspaces, "route_groups"):
                run._workspaces.route_groups = groups.partition(run, separate=True)
            for group in run._workspaces.route_groups:
                model = group.runtime.models[0]
                points[model], check = group.runtime.route_geometry(
                    group.pack(params), group.pack(state), span[model], errors="return"
                )
                groups.transfer_status(check, status, gather=False)
        elif isinstance(span, Mapping):
            raise ValueError("Supply one span for a homogeneous runtime")
        elif isinstance(span.routing, routing.ShortestPath):
            if span.routing.constraint is not None:
                raise UnsupportedQueryError(
                    "Constrained shortest path routing requires a channel solver"
                )
            a, first = run.forward_kinematics(
                params, state, span.start, errors="return"
            )
            b, second = run.forward_kinematics(params, state, span.end, errors="return")
            points = self.evaluate(a, b, None)
            status = run._ops.merge_status(first, second)
        else:
            layout = _span_samples(run.models[0], span)
            grid = layout.link.frame(fraction=layout.link_fractions[None])
            poses, status = run.forward_kinematics(params, state, grid, errors="return")
            key = custom_spans(run.models[0]).get(span)
            samples = params._leaves[key] if key is not None else None
            points = self.evaluate(
                poses, params[layout.link].length, layout.nodes, samples
            )
            period = span_outlet_length_period(span)
            if period is not None:
                check = run._ops.projection.span_outlet_status(
                    run, params[layout.link].length, layout.link.length, period
                )
                status = run._ops.merge_status(status, check)
        if errors == "return":
            return points, status
        status.raise_if_failed()
        return points
