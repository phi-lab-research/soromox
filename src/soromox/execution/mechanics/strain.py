"""Material frame sampling for the selected link's strain field."""

from typing import NamedTuple

import numpy as np

from ...model import Frame, FrameBinding, Link, Model
from ..queries import UnsupportedQueryError
from .traversal import Builder


class StrainMap(NamedTuple):
    """Reference field owner and basis at the requested material coordinates."""

    link: Link
    """Rod link containing the selected frame."""
    basis: np.ndarray
    """Weights with shape (rows, *samples, 6, link coordinates)."""


def strain_map(model: Model, target: Frame, num_worlds: int) -> StrainMap:
    """Resolve a frame to its reference field and scalar basis weights.

    Args:
        model: Selected homogeneous model.
        target: Sample frame on a rod.
        num_worlds: Local world count.

    Returns:
        Resolved link and basis of shape (*grid, 6, link coordinates).
        The first grid axis contains one shared row or one row per world.

    Raises:
        TypeError: If the target has no owning frame.
        UnsupportedQueryError: If the target is not a supported rod location.
        ValueError: If the coordinate rows do not match the world count.
    """
    if not isinstance(target, Frame) or target.owner is None:
        raise TypeError("Expected a rod frame")
    link = model[target.owner]
    if (
        not isinstance(link, Link)
        or link.length is None
        or target.binding
        not in (FrameBinding.BASE, FrameBinding.TIP, FrameBinding.FRACTION)
    ):
        raise UnsupportedQueryError(
            "Sample strain at a rod base, tip or fractional coordinate"
        )
    grid = np.atleast_1d(
        target.coordinate
        if target.coordinate is not None
        else float(target.binding == FrameBinding.TIP)
    )
    if grid.shape[0] not in (1, num_worlds):
        raise ValueError("Frame world count mismatch")
    choice = link.layout.spatial_discretization
    basis = np.zeros((*grid.shape, 6, choice.num_coordinates))
    if choice.basis is not None:
        degree = choice.basis.order
        width = choice.num_coordinates // choice.cells
        components = Builder(model, num_worlds).components[link.layout.v]
        cell = np.minimum((grid * choice.cells).astype(int), choice.cells - 1)
        values = np.polynomial.legendre.legvander(
            2 * (grid * choice.cells - cell) - 1, degree
        )
        for j, axis in enumerate(components):
            basis[..., axis, j] = (cell == j // width) * values[..., j % (degree + 1)]
    return StrainMap(link, basis)
