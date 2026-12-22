"""Channel constraints for shortest tendon paths."""

from __future__ import annotations

from dataclasses import dataclass

from ...cross_sections import CrossSectionProfile, _positive_scalar
from ...specs import LinkSpec


@dataclass(frozen=True, slots=True, kw_only=True)
class CircularLumen:
    """Constrain a span to a centered circular channel.

    Args:
        links: Rod links in traversal order.
        radii: One positive channel radius per link [m].

    Raises:
        ValueError: If links repeat, counts disagree or a channel exceeds
            the cross section or its declared cavity.
    """

    links: tuple[LinkSpec, ...]
    """Backbones traversed from entrance to exit."""
    radii: tuple[float, ...]
    """Channel radii in link order [m]."""

    def __post_init__(self) -> None:
        """Check every cross section knot, including the endpoints of a taper."""
        links = tuple(self.links)
        radii = tuple(_positive_scalar(x, "lumen radius") for x in self.radii)
        if not links or len(set(links)) != len(links) or len(links) != len(radii):
            raise ValueError("A lumen needs one radius per distinct link")
        for link, radius in zip(links, radii, strict=True):
            if not isinstance(link, LinkSpec) or link.cross_section is None:
                raise ValueError("A lumen needs rod geometry")
            cross_section = link.cross_section
            cross_sections = (
                cross_section.cross_sections
                if isinstance(cross_section, CrossSectionProfile)
                else (cross_section,)
            )
            for item in cross_sections:
                dims = item.inner_dimensions or item.dimensions
                limit = min(dims) / (2 if item.shape == "rectangular" else 1)
                if radius > limit:
                    raise ValueError(
                        f"Lumen exceeds cross section or cavity on {link.name!r}"
                    )
        object.__setattr__(self, "links", links)
        object.__setattr__(self, "radii", radii)


@dataclass(frozen=True, slots=True, kw_only=True)
class ShortestPath:
    """Join endpoints by a chord or solve a channel constraint.

    Args:
        lumen: Optional channel. Keep it even when the initial chord fits.

    Raises:
        TypeError: If the constraint type is unsupported.
    """

    lumen: CircularLumen | None = None
    """Channel constraint, or None for a direct chord."""

    def __post_init__(self) -> None:
        """Reject unsupported channel geometry."""
        if self.lumen is not None and not isinstance(self.lumen, CircularLumen):
            raise TypeError("Expected a CircularLumen")
