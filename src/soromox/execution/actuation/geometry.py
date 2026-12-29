"""Material samples for rendering and transmission inspection."""

from functools import lru_cache
from typing import Any

from ...model import Model, Span, routing
from ..arrays import Parameters, State
from ..queries import ErrorPolicy, Query, UnsupportedQueryError
from .layout import SpanLayout, span_layout


@lru_cache(maxsize=64)
def _samples(model: Model, span: Span) -> SpanLayout:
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
        span: Span,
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
            UnsupportedQueryError: If the batch contains different models.
            ValueError: For an invalid error policy.
        """
        run = self.runtime
        if len(run.groups) != 1:
            raise UnsupportedQueryError("Bind span geometry per model")
        if errors not in ("raise", "return"):
            raise ValueError("Unknown error policy")
        if isinstance(span.routing, routing.ShortestPath):
            a, first = run.forward_kinematics(
                params, state, span.start, errors="return"
            )
            b, second = run.forward_kinematics(params, state, span.end, errors="return")
            points = self.evaluate(a, b, None)
            status = run._ops.merge_status(first, second)
        else:
            layout = _samples(run.models[0], span)
            grid = layout.link.frame(fraction=layout.fractions[None])
            poses, status = run.forward_kinematics(params, state, grid, errors="return")
            points = self.evaluate(poses, params[layout.link].length, layout.nodes)
        if errors == "return":
            return points, status
        status.raise_if_failed()
        return points
