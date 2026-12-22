"""Geometric constraints for shortest paths through rod links."""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, sin

import numpy as np

from ...cross_sections import CrossSection, CrossSectionProfile
from ...specs import LinkSpec
from ..custom_implementations import ImplementationSpec


def _validate_links(links: tuple[LinkSpec, ...]) -> tuple[LinkSpec, ...]:
    """Freeze the ordered links supporting a constraint.

    Args:
        links: Rods in traversal order.

    Returns:
        Distinct rods with cross section geometry.

    Raises:
        ValueError: If a link is missing, repeated or lacks a backbone.
    """
    links = tuple(links)
    if not links or len(set(links)) != len(links):
        raise ValueError("A routing constraint requires distinct rod links")
    if any(
        not isinstance(link, LinkSpec) or link.cross_section is None for link in links
    ):
        raise ValueError("A routing constraint needs rod geometry")
    return links


def _half_extents(section: CrossSection) -> np.ndarray:
    """Express the usable region in its local transverse axes.

    Args:
        section: Channel or enclosing rod cross section.

    Returns:
        Two half extents [m], using the cavity of a hollow rod.
    """
    dimensions = section.inner_dimensions or section.dimensions
    if section.shape == "circular":
        return np.repeat(dimensions[0], 2)
    return np.asarray(dimensions) / (2 if section.shape == "rectangular" else 1)


def _fits_inside(channel: CrossSection, boundary: CrossSection) -> bool:
    """Test the complete centered channel against a rod or its cavity.

    Args:
        channel: Channel shape oriented relative to the rod cross section.
        boundary: Enclosing geometry at one profile knot.

    Returns:
        True if the rotated channel lies inside the boundary, including contact.
    """
    c, s = cos(channel.angle), sin(channel.angle)
    # Normalize the enclosing rectangle to the unit square or ellipse to
    # the unit disk. The columns map the channel's unit shape into that space.
    transform = np.array([[c, -s], [s, c]]) * _half_extents(channel)
    transform /= _half_extents(boundary)[:, None]
    if boundary.shape == "rectangular":
        # Support along each wall normal for a box or a disk.
        order = 1 if channel.shape == "rectangular" else 2
        maximum = np.linalg.norm(transform, ord=order, axis=1).max()
    elif channel.shape == "rectangular":
        # Opposite corners have equal norms by central symmetry.
        corners = transform @ np.array([[1, 1], [1, -1]])
        maximum = np.linalg.norm(corners, axis=0).max()
    else:
        # Largest radius of the transformed unit disk.
        maximum = np.linalg.norm(transform, ord=2)
    return bool(maximum <= 1 + 1e-12)


@dataclass(frozen=True, slots=True, kw_only=True)
class Lumen:
    """Constrain a span to a centered channel through one or more links.

    Args:
        links: Rod links in traversal order.
        cross_sections: One solid circular, rectangular or elliptical region per
            link. The angle is relative to the local rod cross section [rad].

    Raises:
        ValueError: If links repeat, counts disagree, or a channel is hollow
            or exceeds the surrounding cross section or cavity.
    """

    links: tuple[LinkSpec, ...]
    """Backbones traversed from entrance to exit."""
    cross_sections: tuple[CrossSection, ...]
    """Admissible transverse regions in traversal order."""

    def __post_init__(self) -> None:
        """Check the channel at every knot, including both ends of a taper."""
        links = _validate_links(self.links)
        sections = tuple(self.cross_sections)
        if len(links) != len(sections):
            raise ValueError("A lumen needs one cross section per link")
        for link, channel in zip(links, sections, strict=True):
            if (
                not isinstance(channel, CrossSection)
                or channel.inner_dimensions is not None
            ):
                raise ValueError("A lumen requires a solid cross section")
            rod = link.cross_section
            assert rod is not None
            boundaries = (
                rod.cross_sections if isinstance(rod, CrossSectionProfile) else (rod,)
            )
            if not all(_fits_inside(channel, boundary) for boundary in boundaries):
                raise ValueError(
                    f"Lumen exceeds cross section or cavity on {link.name!r}"
                )
        object.__setattr__(self, "links", links)
        object.__setattr__(self, "cross_sections", sections)

    def _contains(
        self, index: int, s: np.ndarray, offset_yz: tuple[float, float]
    ) -> bool:
        """Check a material point in every world, including twisting profiles.

        Args:
            index: Link index in traversal order.
            s: Reference distance [m], scalar or one per world.
            offset_yz: Point in material coordinates [m].

        Returns:
            True if the point lies inside or on the channel in every world.
        """
        link = self.links[index]
        section = link.cross_section
        assert section is not None and link.length is not None
        channel = self.cross_sections[index]
        if isinstance(section, CrossSectionProfile):
            angle = np.interp(
                s / link.length,
                section.knots,
                [item.angle for item in section.cross_sections],
            )
        else:
            angle = np.asarray(section.angle)
        angle = angle + channel.angle
        c, sine = np.cos(angle), np.sin(angle)
        y, z = offset_yz
        local = np.stack((c * y + sine * z, -sine * y + c * z), axis=-1)
        order = np.inf if channel.shape == "rectangular" else 2
        distance = np.linalg.norm(local / _half_extents(channel), ord=order, axis=-1)
        return bool(np.all(distance <= 1 + 1e-12))


@dataclass(frozen=True, slots=True, kw_only=True)
class CustomConstraint:
    """Declare a custom admissible region for a shortest path.

    Args:
        links: Rod links traversed by the span, in order.
        implementation: Versioned constraint evaluator and physical parameters.
            The evaluator defines the region in local material coordinates.

    Raises:
        TypeError: If the implementation declaration is missing.
        ValueError: If the links are missing, repeated or lack rod geometry.
    """

    links: tuple[LinkSpec, ...]
    """Backbones supporting the constraint."""
    implementation: ImplementationSpec
    """Evaluator responsible for geometric feasibility, including the endpoints."""

    def __post_init__(self) -> None:
        """Freeze the traversal and validate the evaluator declaration."""
        object.__setattr__(self, "links", _validate_links(self.links))
        if not isinstance(self.implementation, ImplementationSpec):
            raise TypeError("Expected a routing constraint implementation")


@dataclass(frozen=True, slots=True, kw_only=True)
class ShortestPath:
    """Join endpoints by a chord or minimize length subject to a constraint.

    Args:
        constraint: Optional channel or custom region. Keep it even when the
            initial chord fits.

    Raises:
        TypeError: If the constraint type is unsupported.
    """

    constraint: Lumen | CustomConstraint | None = None
    """Admissible region, or None for a direct chord."""

    def __post_init__(self) -> None:
        """Reject unsupported constraints."""
        if self.constraint is not None and not isinstance(
            self.constraint, (Lumen, CustomConstraint)
        ):
            raise TypeError("Expected a Lumen or CustomConstraint")
