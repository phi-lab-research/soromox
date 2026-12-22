"""Shortest paths between two route attachments."""

from __future__ import annotations

from dataclasses import dataclass

from .constraints import CustomConstraint, Lumen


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
