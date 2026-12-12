__all__ = [
    "gauss_quadrature",
    "scale_gaussian_quadrature",
    "scale_interior_gaussian_quadrature",
]

# For documentation purposes
from functools import lru_cache, partial

from jax import Array, jit
from jax import numpy as jnp
from scipy.special import roots_legendre


def gauss_quadrature(
    N_GQ: int, a: Array = jnp.zeros(()), b: Array = jnp.ones(())
) -> tuple[Array, Array, int]:
    """
    Computes the Legendre-Gauss nodes and weights on the interval [0, 1]
    using Legendre-Gauss Quadrature with truncation order N_GQ.

    Args:
        N_GQ (int): order of the truncature.
        a (Array, optional): The lower bound of the interval. Default is 0.0.
        b (Array, optional): The upper bound of the interval. Default is 1.0.

    Returns:
        Xs (Array): The Gauss nodes on [a, b].
        Ws (Array): The Gauss weights on [a, b].
        nGauss (int): The number of Gauss points including boundary points, i.e., N_GQ + 2.
    """

    nodes, weights = _gauss_quadrature_arrays(N_GQ, a, b)
    return nodes, weights, N_GQ + 2


@lru_cache(maxsize=32)
def _reference_rule(count: int):
    """Compute host constants once per order, independent of JAX device and dtype."""
    return roots_legendre(count)


@partial(jit, static_argnames=("N_GQ",))
def _gauss_quadrature_arrays(N_GQ: int, a: Array, b: Array) -> tuple[Array, Array]:
    """Evaluate a Gauss rule using an executable reusable for each order.

    Args:
        N_GQ: Number of interior Gauss nodes; static because it fixes shapes.
        a: Lower interval bound, retained as a dynamic scalar.
        b: Upper interval bound, retained as a dynamic scalar.

    Returns:
        Nodes and weights of shape ``(N_GQ + 2,)``, including zero-weight
        endpoints, on the input device and at the active JAX precision.
    """
    # Only the interval depends on dynamic parameters. Keeping root finding
    # outside the trace avoids unrolling a polynomial recurrence for each order.
    roots, weights = _reference_rule(N_GQ)
    nodes = jnp.asarray(roots, dtype=float)
    interior = (a * (1 - nodes) + b * (1 + nodes)) / 2
    return (
        jnp.concatenate((jnp.array([a]), interior, jnp.array([b]))),
        jnp.pad((b - a) * jnp.asarray(weights, dtype=float) / 2, (1, 1)),
    )


def scale_gaussian_quadrature(
    Xs: Array, Ws: Array, a: Array = jnp.zeros(()), b: Array = jnp.ones(())
) -> tuple[Array, Array]:
    """
    Scale the Gauss nodes and weights from [0, 1] to the interval [a, b].

    Args:
        Xs (Array): The Gauss nodes on [0, 1].
        Ws (Array): The Gauss weights on [0, 1].
        a (Array): The lower bound of the interval.
        b (Array): The upper bound of the interval.

    Returns:
        Xs_scaled (Array): The scaled Gauss nodes on [a, b].
        Ws_scaled (Array): The scaled Gauss weights on [a, b].
    """
    Xs_scaled = a + (b - a) * Xs
    Ws_scaled = Ws * (b - a)
    return Xs_scaled, Ws_scaled


def scale_interior_gaussian_quadrature(
    Xs: Array, Ws: Array, a: Array = jnp.zeros(()), b: Array = jnp.ones(())
) -> tuple[Array, Array]:
    """
    Scale only the non-zero weighted Gauss nodes and weights to ``[a, b]``.

    The PCS quadrature convention includes the interval endpoints with zero
    weights. Dynamics integrals do not need those nodes, so this helper drops
    them before scaling.

    Args:
        Xs (Array): Gauss nodes including zero-weight endpoints.
        Ws (Array): Gauss weights including zero-weight endpoints.
        a (Array): The lower bound of the interval.
        b (Array): The upper bound of the interval.

    Returns:
        Xs_scaled (Array): Scaled interior Gauss nodes on ``[a, b]``.
        Ws_scaled (Array): Scaled interior Gauss weights on ``[a, b]``.
    """
    return scale_gaussian_quadrature(Xs[1:-1], Ws[1:-1], a, b)
