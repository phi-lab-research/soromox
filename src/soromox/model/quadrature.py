"""Gauss–Legendre integration on normalized rod intervals."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from numbers import Integral

import numpy as np


def _integer(value: int, name: str, *, minimum: int = 1) -> int:
    """Validate a discrete layout parameter.

    Args:
        value: Supplied count or degree.
        name: Parameter name for diagnostics.
        minimum: Smallest permitted integer.

    Returns:
        The value as a Python integer.

    Raises:
        ValueError: If the input is boolean, nonintegral or below the minimum.
    """
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


@dataclass(frozen=True, slots=True)
class QuadratureLayout:
    """Store a reference integration grid independently of physical length.

    Multiply both fractions and weights by the current reference length in
    each world to obtain abscissas and weights in meters. The stored values
    are also their respective derivatives with respect to length.

    Args:
        boundaries: Ordered interval endpoints in [0, 1], including both ends.
        fractions: Interior node fractions in ascending order, shape (N,).
        weights: Dimensionless node weights summing to one, shape (N,).
        cell_indices: Zero-based strain cell owning each node, shape (N,).
    """

    boundaries: tuple[float, ...]
    """Interval endpoints as fractions of link length."""
    fractions: tuple[float, ...]
    """Node positions as fractions of link length."""
    weights: tuple[float, ...]
    """Weights for integration with respect to the link fraction."""
    cell_indices: tuple[int, ...]
    """Strain cell of each node, unchanged by additional interval splits."""


@dataclass(frozen=True, slots=True)
class GaussLegendre:
    """Specify the same integration rule for each strain cell.

    Args:
        points: Number of interior nodes per integration interval.
        intervals: Number of equal intervals per cell before physical splits.

    Raises:
        ValueError: If either count is not a positive integer.
    """

    points: int = 5
    """Order of the Gauss–Legendre rule on each interval."""
    intervals: int = 1
    """Number of subdivisions per cell before inserting breakpoints."""

    def __post_init__(self) -> None:
        """Require positive integral counts."""
        object.__setattr__(self, "points", _integer(self.points, "points"))
        object.__setattr__(self, "intervals", _integer(self.intervals, "intervals"))

    def resolve(
        self, *, cells: int = 1, breakpoints: Sequence[float] = ()
    ) -> QuadratureLayout:
        """Map the rule from [-1, 1] onto each reference interval.

        Args:
            cells: Number of equal strain cells along the link.
            breakpoints: Additional split locations as fractions of link length.
                Repeated boundaries, including the two endpoints, count once.

        Returns:
            A length-independent grid in cell, interval and node order.

        Raises:
            ValueError: If the cell count is invalid or a split lies outside
                [0, 1] or is nonfinite.
        """
        cells = _integer(cells, "cells")
        splits = tuple(sorted(set(map(float, breakpoints))))
        if any(not 0 <= point <= 1 for point in splits):
            raise ValueError("Quadrature breakpoints must lie in [0, 1]")
        return _resolve_grid(self, cells, splits)


@lru_cache(maxsize=32)
def _nodes(points: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute the canonical rule once for each point count.

    Args:
        points: Number of Gauss nodes.

    Returns:
        Private arrays of nodes and weights on [-1, 1], both shape (points,).
    """
    return np.polynomial.legendre.leggauss(points)


@lru_cache(maxsize=256)
def _resolve_grid(
    rule: GaussLegendre, cells: int, splits: tuple[float, ...]
) -> QuadratureLayout:
    """Share immutable grids across links with the same partition.

    Args:
        rule: Validated integration rule.
        cells: Number of equal strain cells.
        splits: Additional normalized boundaries.

    Returns:
        Reference intervals and flattened samples in ascending order.
    """
    count = cells * rule.intervals
    edges = np.arange(count + 1) / count
    boundaries = np.union1d(edges, splits) if splits else edges
    nodes, weights = _nodes(rule.points)
    half_width = np.diff(boundaries)[:, None] / 2
    fractions = boundaries[:-1, None] + half_width * (nodes + 1)
    # Locate each interval by its left edge so a split never adds a cell.
    owners = (
        np.searchsorted(edges[:: rule.intervals], boundaries[:-1], side="right") - 1
    )
    return QuadratureLayout(
        boundaries=tuple(boundaries.tolist()),
        fractions=tuple(fractions.ravel().tolist()),
        weights=tuple((half_width * weights).ravel().tolist()),
        cell_indices=tuple(np.repeat(owners, rule.points).tolist()),
    )
