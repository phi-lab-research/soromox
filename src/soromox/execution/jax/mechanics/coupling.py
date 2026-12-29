"""Resolve joint impedances spanning multiple elimination blocks."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax import Array

from ..math.linear_algebra import factor_block, solve_block, solve_with_factors


def solve_coupled_dynamics(
    eliminate: Callable[[Array, Array, Array], tuple[Array, Array]],
    apply: Callable[[Array, Array, Array], Array],
    balance: Callable[[Array, Array, Array, Array], Array],
    blocks: Array,
    transport: Array,
    loads: Array,
    modes: Array,
    drive: Array,
) -> Array:
    """Solve for nonlocal joint efforts with the local tree factors.

    Args:
        eliminate: Factor the local blocks and compute the free acceleration.
        apply: Solve for an additional generalized load.
        balance: Evaluate the local force residual at a given acceleration.
        blocks: Local effective inertias.
        transport: Parent motion maps.
        loads: Local net loads excluding coupled elements.
        modes: Constant rows U of the coupled response U.T @ U.
        drive: Modal load at zero acceleration.

    Returns:
        Acceleration under local and coupled loads.
    """

    def factor(
        matrices: Array, maps: Array, forces: tuple[Array, Array]
    ) -> tuple[Array, tuple[Array, Array, Array]]:
        """Solve for modal effort before applying the velocity correction.

        Args:
            matrices: Local inertia blocks.
            maps: Attachment transforms.
            forces: Local loads and modal drive.

        Returns:
            Acceleration, local factors, mode responses and reduced factor.
        """
        free, factors = eliminate(matrices, maps, forces[0])
        response = jax.vmap(apply, in_axes=(None, None, 0), out_axes=1)(
            factors, maps, modes
        )
        lower = factor_block(jnp.eye(len(modes), dtype=modes.dtype) + modes @ response)
        effort = solve_block(lower, forces[1] - modes @ free)
        return free + response @ effort, (factors, response, lower)

    def solve(saved: tuple[Array, Array, Array], maps: Array, rhs: Array) -> Array:
        """Apply the full inverse to a derivative seed.

        Args:
            saved: Local factors, response columns and reduced factor.
            maps: Attachment transforms.
            rhs: Generalized load or adjoint.

        Returns:
            Coupled solution in velocity coordinates.
        """
        factors, response, lower = saved
        free = apply(factors, maps, rhs)
        return free - response @ solve_block(lower, modes @ free)

    def residual(
        matrices: Array, maps: Array, forces: tuple[Array, Array], a: Array
    ) -> Array:
        """Account for the modal effort at fixed acceleration.

        Args:
            matrices: Local inertia blocks.
            maps: Attachment transforms.
            forces: Local loads and modal drive.
            a: Acceleration in velocity coordinates.

        Returns:
            Complete force imbalance.
        """
        return balance(matrices, maps, forces[0], a) + modes.T @ (modes @ a - forces[1])

    return solve_with_factors(
        factor, solve, residual, blocks, transport, (loads, drive)
    )
