"""Geometry-independent reduction of the elliptical harmonic trial spaces.

The columns retain the first two regular and cavity modes exactly, then add
twelve combinations of the remaining modes obtained from sectional solutions.
These columns span a subspace of the original 64+64 harmonic functions. See tools/generate_ellipse_reduction.py for the
deterministic construction and its geometry domain.
"""

from importlib.resources import files

import numpy as np

MODE_PAIRS = 64
REDUCED_SIZE = 16
QUADRATURE = 96
FAST_MODE_PAIRS = 2
FAST_QUADRATURE = 12

with (
    files(__package__).joinpath("_ellipse_reduction.npz").open("rb") as _stream,
    np.load(_stream) as _data,
):
    SHEAR_BASIS = _data["shear"]
    TORSION_BASIS = _data["torsion"]
SHEAR_BASIS.setflags(write=False)
TORSION_BASIS.setflags(write=False)


def boundary_quadrature(count: int) -> tuple[tuple, tuple, tuple]:
    """Return cosine, sine and full-boundary weights for one quadrant.

    Args:
        count: Number of Gauss–Legendre nodes on [0, pi/2].

    Returns:
        Immutable cosine, sine and weight tuples; weights include four quadrants.
    """
    nodes, weights = np.polynomial.legendre.leggauss(count)
    angles = (nodes + 1) * np.pi / 4
    return tuple(np.cos(angles)), tuple(np.sin(angles)), tuple(weights * np.pi)


QUADRATURE_DATA = boundary_quadrature(QUADRATURE)
FAST_QUADRATURE_DATA = boundary_quadrature(FAST_QUADRATURE)
