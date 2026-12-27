"""Bind material contour queries to a model runtime."""

from __future__ import annotations

from math import pi
from typing import Any

import numpy as np

from ..model import CrossSection, Frame, Link, Model
from .arrays import Parameters, State
from .queries import ErrorPolicy, Query, UnsupportedQueryError
from .status import Status


class Contours(Query):
    """Evaluate outer cross section vertices on the selected material frames."""

    def __call__(
        self,
        params: Parameters,
        state: State,
        target: Frame | dict[Model, Frame],
        *,
        points: int = 32,
        errors: ErrorPolicy = "raise",
    ) -> Any | tuple[Any, Status]:
        """Map reference contours into world coordinates.

        Args:
            params: Current physical fields.
            state: Current state.
            target: Sampled backbone frame, or a mapping per model.
            points: Circumferential vertex count, divisible by four.
            errors: Host check or device diagnostics.

        Returns:
            World positions in meters shaped (worlds, *samples, points, 3),
            grouped by model for heterogeneous batches. With errors="return",
            the second result is the forward kinematics status.

        Raises:
            ValueError: If points is not a positive multiple of four or errors is invalid.
            UnsupportedQueryError: If the target lacks a uniform cross section.
            NumericalError: If a pose evaluation fails and errors is "raise".
        """
        if not isinstance(points, int) or points < 4 or points % 4:
            raise ValueError("points must be a positive multiple of four")
        run = self.runtime
        specs = {}
        for model in run.groups:
            frame = target[model] if isinstance(target, dict) else target
            link = frame.owner.spec if isinstance(frame.owner, Link) else frame.owner
            if link not in model.spec.links or not isinstance(
                link.cross_section, CrossSection
            ):
                raise UnsupportedQueryError("Expected a uniform backbone cross section")
            fields = params[model][link]
            if link.cross_section.shape == "rectangular":
                y, z = fields.cross_section_height, fields.cross_section_width
                corners = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * 0.5
                grid = np.linspace(
                    corners,
                    np.roll(corners, -1, axis=0),
                    points // 4,
                    endpoint=False,
                    axis=1,
                ).reshape(-1, 2)
            else:
                if link.cross_section.shape == "circular":
                    y = z = fields.cross_section_radius
                else:
                    y, z = (
                        fields.cross_section_semi_major,
                        fields.cross_section_semi_minor,
                    )
                angles = np.arange(points) * (2 * pi / points)
                grid = np.stack((np.cos(angles), np.sin(angles)), axis=1)
            specs[model] = (run._ops.array(run, grid), y, z, fields.cross_section_angle)
        poses, status = run.forward_kinematics(params, state, target, errors="return")
        if isinstance(poses, dict):
            result = {m: self.evaluate(t, *specs[m]) for m, t in poses.items()}
        else:
            result = self.evaluate(poses, *specs[run.models[0]])
        if errors == "return":
            return result, status
        if errors != "raise":
            raise ValueError("Choose errors='raise' or errors='return'")
        status.raise_if_failed()
        return result
