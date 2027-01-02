"""Admissible cross sections for shortest path routing."""

from dataclasses import dataclass

import numpy as np

from ...._validation import _as_vector
from ....cross_sections import CrossSection, CrossSectionProfile


def _rotation(angle: float) -> np.ndarray:
    """Rotate section coordinates into the material frame.

    Args:
        angle: Rotation around the link's longitudinal axis in radians.

    Returns:
        Two dimensional rotation in the yz plane.
    """
    c, s = np.cos(angle), np.sin(angle)
    return np.array(((c, -s), (s, c)))


def _radii(section: CrossSection) -> np.ndarray:
    """Resolve the transverse half sizes.

    Args:
        section: Cross section in its principal axes.

    Returns:
        Half extents or semiaxes in meters.
    """
    if section.shape == "rectangular":
        return np.asarray(section.dimensions) / 2
    return np.broadcast_to(section.dimensions, (2,))


def _fits(section: CrossSection, offset: np.ndarray, host: CrossSection) -> bool:
    """Check the complete channel boundary against the rod envelope.

    Args:
        section: Channel in the principal axes of the rod.
        offset: Center of the channel in the same axes.
        host: Local exterior of the rod.

    Returns:
        True when every boundary point fits, including tangencies.
    """
    radii = _radii(host)
    center = offset / radii
    transform = _rotation(section.angle) * _radii(section) / radii[:, None]
    rectangular = section.shape == "rectangular"
    if host.shape == "rectangular":
        extent = np.linalg.norm(transform, ord=1 if rectangular else 2, axis=1)
        return bool(np.all(np.abs(center) + extent <= 1 + 1e-12))
    if rectangular:
        points = np.array(((1, 1), (1, -1), (-1, 1), (-1, -1)))
    else:
        # Stationary squared radii of c + A (cos t, sin t), in tan(t/2).
        # Include t = pi explicitly and handle a constant radius.
        a, b = transform.T
        u, v = center @ a, center @ b
        w, d = a @ b, b @ b - a @ a
        roots = np.roots([w - v, -2 * (u + d), -6 * w, 2 * (d - u), v + w])
        angles = np.r_[0, np.pi, 2 * np.arctan(roots.real)]
        points = np.column_stack((np.cos(angles), np.sin(angles)))
    return bool(
        np.all(np.linalg.norm(center + points @ transform.T, axis=1) <= 1 + 1e-12)
    )


@dataclass(frozen=True, slots=True)
class Channel:
    """Constrain a cable centerline to a passage along one rod span.

    Args:
        cross_section: Admissible solid disk, ellipse or rectangle in the
            principal axes of the rod. Its angle adds to the rod twist.
        offset_yz: Center in those axes in meters, before the channel rotation.

    Raises:
        ValueError: If the section is hollow or the offset is invalid.
        TypeError: If the section is not a CrossSection.
    """

    cross_section: CrossSection
    """Admissible cross section of the cable centerline."""
    offset_yz: tuple[float, float] = (0.0, 0.0)
    """Offset from the backbone in the local cross section axes [m]."""

    def __post_init__(self) -> None:
        """Freeze the geometry and reject nonconvex sections."""
        if not isinstance(self.cross_section, CrossSection):
            raise TypeError("Channel requires a CrossSection")
        if self.cross_section.inner_dimensions is not None:
            raise ValueError("Channel requires a solid admissible region")
        object.__setattr__(
            self, "offset_yz", _as_vector(self.offset_yz, 2, "offset_yz")
        )

    def residual(self, offset_yz: tuple[float, float], *, angle: float = 0.0) -> float:
        """Evaluate the channel boundary in the material frame.

        Args:
            offset_yz: Point relative to the backbone in meters.
            angle: Local cross section rotation of the rod in radians.

        Returns:
            Dimensionless residual, nonpositive inside the channel.
        """
        local = _rotation(angle).T @ _as_vector(offset_yz, 2, "offset_yz")
        section = self.cross_section
        point = _rotation(section.angle).T @ (local - self.offset_yz)
        order = np.inf if section.shape == "rectangular" else 2
        return float(np.linalg.norm(point / _radii(section), ord=order) - 1)

    def _validate_span(
        self,
        profile: CrossSection | CrossSectionProfile,
        start: np.ndarray,
        end: np.ndarray,
        entrance: tuple[float, float],
        exit: tuple[float, float],
    ) -> None:
        """Check the envelope and both attachments for every world.

        Args:
            profile: Host geometry along the rod.
            start: Entrance fractions.
            end: Exit fractions in the same world order.
            entrance: Material offset of the entrance.
            exit: Material offset of the exit.

        Raises:
            ValueError: On zero length, invalid fractions or infeasible geometry.
        """
        if isinstance(profile, CrossSectionProfile):
            knots, sections = profile.knots, profile.cross_sections
        else:
            knots, sections = (0.0, 1.0), (profile, profile)
        if np.any(start == end):
            raise ValueError("Channel spans require distinct abscissas")
        for first, last in zip(
            *[a.flat for a in np.broadcast_arrays(start, end)], strict=True
        ):
            lo, hi = sorted((first, last))
            if not 0 <= lo < hi <= 1:
                raise ValueError("Channel span lies outside its link")
            # For each fixed channel point the normalized squared distance
            # is convex between knots with affine host dimensions.
            for fraction in (first, last, *(k for k in knots if lo < k < hi)):
                dims = tuple(
                    np.interp(fraction, knots, values)
                    for values in zip(*(s.dimensions for s in sections), strict=True)
                )
                if not _fits(
                    self.cross_section,
                    np.asarray(self.offset_yz),
                    CrossSection(sections[0].shape, dims),
                ):
                    raise ValueError("Channel extends outside the rod cross section")
                if fraction in (first, last):
                    angle = np.interp(fraction, knots, [s.angle for s in sections])
                    if (
                        self.residual(
                            entrance if fraction == first else exit, angle=angle
                        )
                        > 1e-12
                    ):
                        raise ValueError("Attachment lies outside the channel")


@dataclass(frozen=True, slots=True)
class ShortestPath:
    """Minimize length between the attachments of a span.

    Args:
        constraint: Optional channel on the link owning both attachments.
            Omit to join the endpoints by a straight chord.

    Raises:
        TypeError: If the constraint type is unsupported.
    """

    constraint: Channel | None = None
    """Admissible geometry, or None for a free chord."""

    def __post_init__(self) -> None:
        """Reject unsupported constraints at construction."""
        if self.constraint is not None and not isinstance(self.constraint, Channel):
            raise TypeError("Expected a routing Channel")
