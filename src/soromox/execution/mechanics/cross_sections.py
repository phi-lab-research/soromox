"""Sample the outer contours of uniform rod cross sections."""

from __future__ import annotations

from typing import Any

import numpy as np

from ...model import CrossSection, Frame, Link, LinkSpec, Model
from ..arrays import Parameters, State
from ..queries import ErrorPolicy, Query, UnsupportedQueryError
from ..status import Status


def reference_grid(rectangular: bool, points: int) -> np.ndarray:
    """Sample the boundary once in dimensionless material coordinates.

    Args:
        rectangular: Use the unit square with a vertex at each corner.
            Circles and ellipses share the unit circle.
        points: Number of vertices, divisible by four.

    Returns:
        Counterclockwise (points, 2) coordinates in the yz plane, without
        repeating the initial vertex.
    """
    if rectangular:
        corners = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * 0.5
        return np.linspace(
            corners, np.roll(corners, -1, axis=0), points // 4, endpoint=False, axis=1
        ).reshape(-1, 2)
    angles = np.arange(points) * (2 * np.pi / points)
    return np.stack((np.cos(angles), np.sin(angles)), axis=1)


def _link(model: Model, frame: Frame) -> LinkSpec:
    """Resolve the source of one uniform cross section.

    Args:
        model: Model selected for this group of worlds.
        frame: Material frame or grid on a rod.

    Returns:
        Physical link owning the dimensions and angle.

    Raises:
        TypeError: If the target is not a frame.
        UnsupportedQueryError: If the frame lacks a uniform rod cross section.
    """
    if not isinstance(frame, Frame):
        raise TypeError("Supply a target Frame")
    link = frame.owner.spec if isinstance(frame.owner, Link) else frame.owner
    if (
        not isinstance(link, LinkSpec)
        or link not in model.spec.links
        or not isinstance(link.cross_section, CrossSection)
    ):
        raise UnsupportedQueryError("Expected a uniform backbone cross section")
    return link


class CrossSectionContours(Query):
    """Evaluate outer cross section vertices on the selected material frames."""

    def _project(
        self, params: Parameters, model: Model, link: LinkSpec, poses: Any, points: int
    ) -> Any:
        """Project one group with the current dimensions and orientations.

        Args:
            params: Physical fields of the runtime.
            model: Owner of the world group.
            link: Source of the uniform cross section.
            poses: Sampled material frames in world coordinates.
            points: Vertex count around each contour.

        Returns:
            Native vertex array for the group.
        """
        section = link.cross_section
        assert isinstance(section, CrossSection)
        fields = params[model][link]
        if section.shape == "rectangular":
            y, z = fields.cross_section_height, fields.cross_section_width
        elif section.shape == "circular":
            y = z = fields.cross_section_radius
        else:
            y, z = fields.cross_section_semi_major, fields.cross_section_semi_minor
        return self.evaluate(
            poses,
            y,
            z,
            fields.cross_section_angle,
            rectangular=section.shape == "rectangular",
            points=points,
        )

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
            ValueError: If the vertex count, model keys or error policy are invalid.
            UnsupportedQueryError: If the target lacks a uniform cross section.
            NumericalError: If a pose evaluation fails and errors is "raise".
        """
        if not isinstance(points, int) or points < 4 or points % 4:
            raise ValueError("points must be a positive multiple of four")
        if errors not in ("raise", "return"):
            raise ValueError("Choose errors='raise' or errors='return'")
        run = self.runtime
        if isinstance(target, dict) and target.keys() != run.groups.keys():
            raise ValueError("Supply a target for each distinct model")
        if len(run.groups) == 1:
            model = run.models[0]
            frame = target[model] if isinstance(target, dict) else target
            link = _link(model, frame)
            poses, status = run.forward_kinematics(
                params, state, frame, errors="return"
            )
            vertices = self._project(params, model, link, poses, points)
        else:
            if not isinstance(target, dict):
                raise ValueError("Supply a target for each distinct model")
            links = {model: _link(model, frame) for model, frame in target.items()}
            poses, status = run.forward_kinematics(
                params, state, target, errors="return"
            )
            vertices = {
                model: self._project(params, model, links[model], group, points)
                for model, group in poses.items()
            }
        if errors == "return":
            return vertices, status
        status.raise_if_failed()
        return vertices
