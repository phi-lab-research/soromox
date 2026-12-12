"""Generate a local cubic spline approximation of hollow-ellipse section solutions.

The reference uses 64+64 harmonic modes and 256 boundary nodes per quadrant.
A 33x33x33 Chebyshev grid spans log(a/b) in +-log(5.2) and each cavity
log-odds in +-log(199), corresponding to fractions 0.005..0.995. Spectral
compression suppresses small reference-solve fluctuations before resampling
to a 25x25x25 uniform grid and constructing a not-a-knot cubic spline.

The five outputs are logs of both shear factors at nu=0 and 0.5 and of
J/(a*b)^2. Runtime restrictions provide exact circular and homothetic limits.
Run with single-thread BLAS; --workers controls independent reference solves.
Only functional coefficients are written, without validation or timing data.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from generate_ellipse_reduction import _system
from scipy.fft import dctn
from scipy.interpolate import make_interp_spline
from scipy.linalg import svd
from scipy.special import expit

ORDER = 33
LOG_ASPECT = np.log(5.2)
LOG_ODDS = np.log(199.0)


def _reference(parameters):
    """Evaluate five logarithmic properties from the full harmonic reference.

    Args:
        parameters: Outer aspect ratio and two independent cavity fractions.

    Returns:
        Two shear factors at each of nu=0,0.5, followed by normalized torsion,
        all represented by natural logarithms.
    """
    aspect, alpha, beta = parameters
    outer = np.array([np.sqrt(aspect), 1 / np.sqrt(aspect)])
    inner = outer * np.array([alpha, beta])
    area = np.pi * (np.prod(outer) - np.prod(inner))
    moments = np.pi / 4 * (outer**3 * outer[::-1] - inner**3 * inner[::-1])
    integrals = []
    for o, i in [(outer, inner), (outer[::-1], inner[::-1])]:
        _, _, moment, coefficients = _system(o, i, False)
        v = moment @ coefficients
        v[0] -= np.pi / 24 * (o[0] ** 5 * o[1] - i[0] ** 5 * i[1])
        integrals.append(v)
    values = []
    for nu in [0.0, 0.5]:
        fw = np.array(integrals) @ np.array([1.0, nu])
        values.extend(
            2
            * (1 + nu)
            * moments**2
            / (area * fw - nu / 2 * moments * (moments - moments[::-1]))
        )
    _, rhs, _, coefficients = _system(outer, inner, True)
    values.append(sum(moments) - rhs[:, 0] @ coefficients[:, 0])
    return np.log(values)


def _factor(coefficients):
    """Compress the polynomial tensor and enforce axis-exchange symmetry.

    Args:
        coefficients: Chebyshev coefficients with shape (33,33,33,5).

    Returns:
        Symmetric coefficient tensor after rank-20/32 spectral compression.
    """
    n = ORDER
    u, s, v = svd(coefficients.reshape(n, -1), full_matrices=False)
    first = u[:, :20]
    rest = (s[:20, None] * v[:20]).reshape(20 * n, n * 5)
    u, s, v = svd(rest, full_matrices=False)
    middle = u[:, :32].reshape(20, n, 32)
    last = (s[:32, None] * v[:32]).reshape(32, n, 5)
    c = np.einsum("ia,ajb,bkp->ijkp", first, middle, last, optimize=True)
    # Axis exchange reverses log(a/b), swaps cavity axes and shear directions.
    c = 0.5 * (
        c
        + (-1.0) ** np.arange(n)[:, None, None, None]
        * c.transpose(0, 2, 1, 3)[:, :, :, [1, 0, 3, 2, 4]]
    )
    return c


def _local_spline(coefficients, size=25):
    """Resample a spectral tensor into local cubic spline coefficients.

    Args:
        coefficients: Symmetric spectral tensor with shape (33,33,33,5).
        size: Number of uniform sample nodes per coordinate.

    Returns:
        Tensor cubic coefficients and their common knot vector.
    """
    nodes = np.linspace(-1.0, 1.0, size)
    basis = np.polynomial.chebyshev.chebvander(nodes, ORDER - 1)
    samples = np.einsum("ai,ijkp->ajkp", basis, coefficients, optimize=True)
    samples = np.einsum("bj,ajkp->abkp", basis, samples, optimize=True)
    samples = np.einsum("ck,abkp->abcp", basis, samples, optimize=True)
    for axis in range(3):
        fit = make_interp_spline(nodes, samples, k=3, axis=axis)
        samples = np.moveaxis(fit.c, 0, axis)
    return samples, fit.t


def generate(destination, workers):
    """Write reproducible coefficients for both execution backends.

    Args:
        destination: Output npz path.
        workers: Number of independent reference workers.

    Returns:
        None. Writes only the runtime spline coefficients and knot vector.
    """
    n = ORDER
    nodes = np.cos(np.pi * np.arange(n) / (n - 1))
    aspect = np.exp(LOG_ASPECT * nodes)
    fractions = expit(LOG_ODDS * nodes)
    points = (
        np.array(np.meshgrid(aspect, fractions, fractions, indexing="ij"))
        .reshape(3, -1)
        .T
    )
    with ProcessPoolExecutor(max_workers=workers) as pool:
        values = np.array(list(pool.map(_reference, points, chunksize=16))).reshape(
            n, n, n, 5
        )
    c = dctn(values, type=1, axes=(0, 1, 2)) / (n - 1) ** 3
    for axis in range(3):
        index = [slice(None)] * 4
        index[axis] = [0, -1]
        c[tuple(index)] *= 0.5
    coefficients, knots = _local_spline(_factor(c))
    np.savez_compressed(destination, coefficients=coefficients, knots=knots)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "src/soromox/systems/components/_ellipse_surrogate.npz",
    )
    args = parser.parse_args()
    generate(args.output, args.workers)
