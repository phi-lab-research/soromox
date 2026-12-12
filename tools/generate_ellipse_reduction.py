"""Generate the geometry-independent harmonic reduction used by both backends.

Run from a checkout with NumPy and SciPy installed. The reference is the original
64+64-mode Galerkin model with 256 Gauss nodes per quadrant. Snapshots span outer
aspect ratios 1..5 and independent cavity fractions 0.01..0.99: the 144-case
Cartesian validation grid plus 256 deterministic Sobol samples. Both shear
orientations and both coefficients of the affine Poisson-ratio load are retained.

The first two regular and first two cavity modes remain explicit. A weighted
proper orthogonal decomposition supplies the other twelve coordinates. Torsion
coordinates have definite parity under axis exchange. This is a reduced trial
space for the same boundary-value problem, not interpolation of section outputs.
"""

from pathlib import Path

import numpy as np
from scipy.linalg import solve
from scipy.stats import qmc

PAIRS = 64
SIZE = 16
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(256)
_ANGLES = (_NODES + 1) * np.pi / 4
_WEIGHTS *= np.pi


def _boundary_modes(outer, inner, cavity, torsion):
    """Evaluate the original harmonic functions on a reference boundary.

    Args:
        outer: Normalized outer semiaxes, shape (2,).
        inner: Normalized cavity semiaxes, shape (2,).
        cavity: Whether to evaluate the cavity contour.
        torsion: Select imaginary even instead of real odd harmonics.

    Returns:
        Coordinates, weighted normal components, values and normal derivatives.
    """
    a, b = inner if cavity else outer
    cosine, sine = np.cos(_ANGLES), np.sin(_ANGLES)
    x, y = a * cosine, b * sine
    nx, ny = b * cosine, a * sine
    if cavity:
        nx, ny = -nx, -ny
    z = x + 1j * y
    scale = 2 / sum(outer)
    ratio = (outer[0] - outer[1]) / sum(outer)
    p = [np.full_like(z, 2), scale * z]
    d = [np.zeros_like(z), np.full_like(z, scale)]
    for _ in range(2, 2 * PAIRS + 1):
        p.append(scale * z * p[-1] - ratio * p[-2])
        d.append(scale * p[-2] + scale * z * d[-1] - ratio * d[-2])
    powers = np.arange(2 if torsion else 1, 2 * PAIRS + 1, 2)
    if cavity:
        root = inner[1] * cosine + 1j * inner[0] * sine
        q = cosine - 1j * sine
    else:
        root = z * np.sqrt(1 - (inner[0] ** 2 - inner[1] ** 2) / z**2)
        q = sum(inner) / (z + root)
    inverse = q[:, None] ** powers
    v = np.column_stack((np.array(p)[powers].T, inverse))
    dv = np.column_stack((np.array(d)[powers].T, -powers * inverse / root[:, None]))
    if torsion:
        h, dn = v.imag, dv.imag * nx[:, None] + dv.real * ny[:, None]
    else:
        h, dn = v.real, dv.real * nx[:, None] - dv.imag * ny[:, None]
    return x, y, nx, ny, h, dn


def _system(outer, inner, torsion):
    """Solve the full reference problem for constant and Poisson-dependent loads.

    Args:
        outer: Normalized outer semiaxes.
        inner: Normalized cavity semiaxes.
        torsion: Whether to solve the torsional problem.

    Returns:
        Energy matrix, two load vectors, shear moment vector, and coefficients.
    """
    g = np.zeros((2 * PAIRS, 2 * PAIRS))
    rhs = np.zeros((2 * PAIRS, 2))
    moment = np.zeros(2 * PAIRS)
    for cavity in (False, True):
        x, y, nx, ny, h, dn = _boundary_modes(outer, inner, cavity, torsion)
        weighted = h.T * _WEIGHTS
        g += weighted @ dn
        if torsion:
            rhs[:, 0] += weighted @ (y * nx - x * ny)
        else:
            rhs[:, 0] += weighted @ (x * x * nx)
            rhs[:, 1] += weighted @ ((x * x - y * y) * nx / 2 + x * y * ny)
            moment += weighted @ (x * x * nx / 2) - (dn.T * _WEIGHTS) @ (x * x * x / 6)
    g = (g + g.T) / 2
    diagonal = np.sqrt(np.diag(g))
    coefficients = (
        solve(
            g / diagonal[:, None] / diagonal,
            rhs / diagonal[:, None],
            assume_a="pos",
        )
        / diagonal[:, None]
    )
    return g, rhs, moment, coefficients


def _coefficients(outer, inner, torsion):
    """Return full harmonic coefficients for the requested sectional load.

    Args:
        outer: Normalized outer semiaxes.
        inner: Normalized cavity semiaxes.
        torsion: Select torsional rather than flexural warping.

    Returns:
        A (128, 2) coefficient array; torsion uses only its first column.
    """
    return _system(outer, inner, torsion)[3]


def _basis(snapshots, torsion):
    """Build energy-scaled snapshot coordinates with exact low harmonic modes.

    Args:
        snapshots: Reference coefficient matrices.
        torsion: Whether to impose parity under axis exchange.

    Returns:
        A (128, 16) fixed harmonic reduction matrix.
    """
    powers = np.tile(np.arange(2 if torsion else 1, 2 * PAIRS + 1, 2), 2)
    scale = np.sqrt(powers)
    data = np.concatenate(snapshots, axis=1) * scale[:, None]
    data /= np.maximum(np.linalg.norm(data, axis=0, keepdims=True), 1e-30)
    fixed = [0, 1, PAIRS, PAIRS + 1]
    data[fixed] = 0
    if torsion:
        candidates = []
        for parity in (0, 1):
            rows = np.arange(parity, 2 * PAIRS, 2)
            vectors, singular, _ = np.linalg.svd(data[rows], full_matrices=False)
            for index, magnitude in enumerate(singular):
                vector = np.zeros(2 * PAIRS)
                vector[rows] = vectors[:, index]
                candidates.append((magnitude, vector))
        candidates.sort(key=lambda item: item[0], reverse=True)
        modes = np.column_stack([v for _, v in candidates[: SIZE - len(fixed)]])
    else:
        modes = np.linalg.svd(data, full_matrices=False)[0][:, : SIZE - len(fixed)]
    modes[fixed] = 0
    for column in range(modes.shape[1]):
        if modes[np.argmax(np.abs(modes[:, column])), column] < 0:
            modes[:, column] *= -1
    return np.column_stack((np.eye(2 * PAIRS)[:, fixed], modes / scale[:, None]))


def generate(destination: Path) -> None:
    """Write the two reduction matrices without retaining snapshot datasets.

    Args:
        destination: Output npz resource path.

    Returns:
        None. Writes shear and torsion arrays to destination.
    """
    fractions = (0.01, 0.1, 0.4, 0.7, 0.9, 0.99)
    cases = [
        (a, x, y)
        for a in (1.0, 1.052 / 0.679, 2.0, 5.0)
        for x in fractions
        for y in fractions
    ]
    samples = qmc.Sobol(3, scramble=True, seed=224).random_base2(9)[::2]
    cases.extend(
        zip(
            np.exp(np.log(5) * samples[:, 0]),
            0.01 + 0.98 * samples[:, 1],
            0.01 + 0.98 * samples[:, 2],
            strict=True,
        )
    )
    shear, torsion = [], []
    for aspect, alpha, beta in cases:
        outer = np.array([aspect, 1.0]) / np.sqrt(aspect)
        inner = outer * np.array([alpha, beta])
        shear.extend(
            (
                _coefficients(outer, inner, False),
                _coefficients(outer[::-1], inner[::-1], False),
            )
        )
        torsion.append(_coefficients(outer, inner, True)[:, :1])
    np.savez_compressed(
        destination, shear=_basis(shear, False), torsion=_basis(torsion, True)
    )


if __name__ == "__main__":
    generate(
        Path(__file__).resolve().parents[1]
        / "src/soromox/systems/components/_ellipse_reduction.npz"
    )
