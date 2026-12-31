"""Resolve coordinate impedances spanning multiple elimination blocks."""

from collections.abc import Callable

import jax.numpy as jnp
from jax import Array

from ..math.linear_algebra import factor_block, solve_block, solve_with_factors
from .inertia_solve import solve_generalized_loads


def solve_with_coordinate_impedance(
    eliminate_blocks: Callable[[Array, Array, Array], tuple[Array, Array]],
    solve_with_recursive_factors: Callable[[Array, Array, Array], Array],
    eval_force_residual: Callable[[Array, Array, Array, Array], Array],
    inertia_blocks: Array,
    attachment_maps: Array,
    block_loads: Array,
    impedance_factor: Array,
    projected_load: Array,
    extra_loads: Array | None = None,
    solve_additional_loads: Array | None = None,
) -> Array:
    """Solve for nonlocal impedance efforts with the local tree factors.

    Args:
        eliminate_blocks: Factor the local blocks and compute the free acceleration.
        solve_with_recursive_factors: Solve for an additional generalized load.
        eval_force_residual: Evaluate the local force residual at a given acceleration.
        inertia_blocks: Local effective inertias.
        attachment_maps: Parent motion maps.
        block_loads: Local net loads excluding coupled elements.
        impedance_factor: Constant rows U of the coupled effective inertia U.T @ U.
        projected_load: Projected load at zero acceleration.
        extra_loads: Additional load rows for the same effective inertia.
        solve_additional_loads: Solve columns after the first when true or None. False returns zeros for those columns.

    Returns:
        Acceleration under local and coupled loads.
    """

    def factor(
        inertia_blocks: Array, attachment_maps: Array, loads: tuple[Array, Array]
    ) -> tuple[Array, tuple[Array, Array, Array]]:
        """Solve for projected effort before correcting the acceleration.

        Args:
            inertia_blocks: Local inertia blocks.
            attachment_maps: Attachment transforms.
            loads: Local loads and projected drive.

        Returns:
            Acceleration, local factors, accelerations for impedance directions and reduced factor.
        """
        uncoupled_acceleration, recursive_factors = eliminate_blocks(
            inertia_blocks, attachment_maps, loads[0]
        )
        impedance_accelerations = solve_generalized_loads(
            lambda generalized_load: solve_with_recursive_factors(
                recursive_factors, attachment_maps, generalized_load
            ),
            impedance_factor,
        )
        reduced_cholesky_factor = factor_block(
            jnp.eye(len(impedance_factor), dtype=impedance_factor.dtype)
            + impedance_factor @ impedance_accelerations
        )
        projected_effort = solve_block(
            reduced_cholesky_factor,
            loads[1] - impedance_factor @ uncoupled_acceleration,
        )
        return uncoupled_acceleration + impedance_accelerations @ projected_effort, (
            recursive_factors,
            impedance_accelerations,
            reduced_cholesky_factor,
        )

    def solve(
        saved: tuple[Array, Array, Array], attachment_maps: Array, rhs: Array
    ) -> Array:
        """Apply the full inverse to a generalized load or adjoint.

        Args:
            saved: Local factors, acceleration columns and reduced factor.
            attachment_maps: Attachment transforms.
            rhs: Generalized load or adjoint.

        Returns:
            Coupled solution in velocity coordinates.
        """
        recursive_factors, impedance_accelerations, reduced_cholesky_factor = saved
        uncoupled_acceleration = solve_with_recursive_factors(
            recursive_factors, attachment_maps, rhs
        )
        return uncoupled_acceleration - impedance_accelerations @ solve_block(
            reduced_cholesky_factor, impedance_factor @ uncoupled_acceleration
        )

    def residual(
        inertia_blocks: Array,
        attachment_maps: Array,
        loads: tuple[Array, Array],
        a: Array,
    ) -> Array:
        """Account for the projected effort at fixed acceleration.

        Args:
            inertia_blocks: Local inertia blocks.
            attachment_maps: Attachment transforms.
            loads: Local loads and projected drive.
            a: Acceleration in velocity coordinates.

        Returns:
            Complete force imbalance.
        """
        return eval_force_residual(
            inertia_blocks, attachment_maps, loads[0], a
        ) + impedance_factor.T @ (impedance_factor @ a - loads[1])

    return solve_with_factors(
        factor,
        solve,
        residual,
        inertia_blocks,
        attachment_maps,
        (block_loads, projected_load),
        extra_loads,
        solve_additional_loads,
    )
