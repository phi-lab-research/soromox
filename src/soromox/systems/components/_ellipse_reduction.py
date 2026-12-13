"""Geometry-independent reduction of the elliptical harmonic trial spaces.

The bases preserve the first two regular and cavity modes and add twelve
combinations of higher modes. See tools/ellipse/generate_reduction.py for
the construction and the range of geometries used.
"""

from importlib.resources import files

import numpy as np

with (
    files(__package__).joinpath("_ellipse_reduction.npz").open("rb") as _stream,
    np.load(_stream) as _data,
):
    SHEAR_BASIS = _data["shear"]
    TORSION_BASIS = _data["torsion"]
SHEAR_BASIS.setflags(write=False)
TORSION_BASIS.setflags(write=False)

MODE_PAIRS = SHEAR_BASIS.shape[0] // 2
REDUCED_SIZE = SHEAR_BASIS.shape[1]


def _boundary_quadrature() -> tuple[tuple, tuple, tuple]:
    """Return quadrant cosines and sines with weights for all four quadrants."""
    nodes, weights = np.polynomial.legendre.leggauss(96)
    angles = (nodes + 1) * np.pi / 4
    return tuple(np.cos(angles)), tuple(np.sin(angles)), tuple(weights * np.pi)


QUADRATURE_DATA = _boundary_quadrature()
