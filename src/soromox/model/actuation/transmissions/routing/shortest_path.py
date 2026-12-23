"""Shortest paths between two route attachments."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ShortestPath:
    """Join two attachments by the straight chord between them."""
