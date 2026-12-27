"""Differentiate the forward dynamics equation at its solved acceleration."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax import Array

from ..math.linear_algebra import solve_policy


def solve_with_factors(
    factor: Callable[[Array, Array, Array], tuple[Array, Array]],
    solve: Callable[[Array, Array, Array], Array],
    residual: Callable[[Array, Array, Array, Array], Array],
    blocks: Array,
    transport: Array,
    loads: Array,
) -> Array:
    """Keep the fused primal and apply its factors to residual variations.

    Args:
        factor: Eliminate inertia and loads together, returning solution and factors.
        solve: Apply saved factors and attachment maps to a new force.
        residual: Project inertial effort minus applied load at fixed acceleration.
        blocks: Original local kinetic matrices.
        transport: Motion maps from parent blocks to child boundaries.
        loads: Local efforts including the spatial boundary loads.

    Returns:
        Generalized acceleration. The mixed rule reuses the same factors
        for both directions. Autodiff differentiates explicit elimination.
    """
    if solve_policy.get() != "mixed":
        return factor(blocks, transport, loads)[0]

    @jax.custom_jvp
    def implicit(matrices: Array, maps: Array, forces: Array) -> Array:
        """Run the primal elimination for one world.

        Args:
            matrices: Local kinetic blocks.
            maps: Boundary transforms.
            forces: Local net loads.

        Returns:
            Generalized acceleration.
        """
        return factor(matrices, maps, forces)[0]

    @implicit.defjvp
    def differentiate(
        primals: tuple[Array, ...], tangents: tuple[Array, ...]
    ) -> tuple[Array, Array]:
        """Differentiate the force balance with the acceleration held fixed.

        Args:
            primals: Original blocks, maps and loads.
            tangents: Their variations.

        Returns:
            Acceleration and its variation with a symmetric transpose solve.
        """
        matrices, maps, forces = primals
        value, factors = factor(*primals)
        _, change = jax.jvp(lambda *args: residual(*args, value), primals, tangents)
        tangent = jax.lax.custom_linear_solve(
            lambda x: residual(matrices, maps, jnp.zeros_like(forces), x),
            -change,
            solve=lambda _, rhs: solve(factors, maps, rhs),
            symmetric=True,
        )
        return value, tangent

    return implicit(blocks, transport, loads)
