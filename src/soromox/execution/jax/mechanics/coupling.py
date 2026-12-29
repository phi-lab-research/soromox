"""Resolve joint impedances spanning multiple elimination blocks."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax import Array

from ..math.linear_algebra import factor_block, solve_block, solve_with_factors


def solve_coupled_dynamics(
    eliminate_blocks: Callable[[Array, Array, Array], tuple[Array, Array]],
    solve_with_recursive_factors: Callable[[Array, Array, Array], Array],
    eval_force_residual: Callable[[Array, Array, Array, Array], Array],
    inertia_blocks: Array,
    attachment_maps: Array,
    block_loads: Array,
    mode_matrix: Array,
    modal_load: Array,
) -> Array:
    """Solve for nonlocal joint efforts with the local tree factors.

    Args:
        eliminate_blocks: Factor the local blocks and compute the free acceleration.
        solve_with_recursive_factors: Solve for an additional generalized load.
        eval_force_residual: Evaluate the local force residual at a given acceleration.
        inertia_blocks: Local effective inertias.
        attachment_maps: Parent motion maps.
        block_loads: Local net loads excluding coupled elements.
        mode_matrix: Constant rows U of the coupled response U.T @ U.
        modal_load: Modal load at zero acceleration.

    Returns:
        Acceleration under local and coupled loads.
    """

    def factor(
        inertia_blocks: Array, attachment_maps: Array, loads: tuple[Array, Array]
    ) -> tuple[Array, tuple[Array, Array, Array]]:
        """Solve for modal effort before applying the velocity correction.

        Args:
            inertia_blocks: Local inertia blocks.
            attachment_maps: Attachment transforms.
            loads: Local loads and modal drive.

        Returns:
            Acceleration, local factors, mode responses and reduced factor.
        """
        has_floating_base, recursive_factors = eliminate_blocks(
            inertia_blocks, attachment_maps, loads[0]
        )
        mode_accelerations = jax.vmap(
            solve_with_recursive_factors, in_axes=(None, None, 0), out_axes=1
        )(recursive_factors, attachment_maps, mode_matrix)
        reduced_cholesky_factor = factor_block(
            jnp.eye(len(mode_matrix), dtype=mode_matrix.dtype)
            + mode_matrix @ mode_accelerations
        )
        modal_effort = solve_block(
            reduced_cholesky_factor, loads[1] - mode_matrix @ has_floating_base
        )
        return has_floating_base + mode_accelerations @ modal_effort, (
            recursive_factors,
            mode_accelerations,
            reduced_cholesky_factor,
        )

    def solve(
        saved: tuple[Array, Array, Array], attachment_maps: Array, rhs: Array
    ) -> Array:
        """Apply the full inverse to a derivative seed.

        Args:
            saved: Local factors, response columns and reduced factor.
            attachment_maps: Attachment transforms.
            rhs: Generalized load or adjoint.

        Returns:
            Coupled solution in velocity coordinates.
        """
        recursive_factors, mode_accelerations, reduced_cholesky_factor = saved
        has_floating_base = solve_with_recursive_factors(
            recursive_factors, attachment_maps, rhs
        )
        return has_floating_base - mode_accelerations @ solve_block(
            reduced_cholesky_factor, mode_matrix @ has_floating_base
        )

    def residual(
        inertia_blocks: Array,
        attachment_maps: Array,
        loads: tuple[Array, Array],
        a: Array,
    ) -> Array:
        """Account for the modal effort at fixed acceleration.

        Args:
            inertia_blocks: Local inertia blocks.
            attachment_maps: Attachment transforms.
            loads: Local loads and modal drive.
            a: Acceleration in velocity coordinates.

        Returns:
            Complete force imbalance.
        """
        return eval_force_residual(
            inertia_blocks, attachment_maps, loads[0], a
        ) + mode_matrix.T @ (mode_matrix @ a - loads[1])

    return solve_with_factors(
        factor,
        solve,
        residual,
        inertia_blocks,
        attachment_maps,
        (block_loads, modal_load),
    )
