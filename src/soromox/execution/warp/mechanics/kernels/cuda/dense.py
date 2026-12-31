# ruff: noqa: UP018
"""Solve a dense system after all entries have been assembled."""

import warp as wp

from .....status import StatusCode
from ...dense import eval_forward_dynamics, factor_and_solve

wp.set_module_options({"enable_backward": False})
_INVALID_INPUT = wp.constant(int(StatusCode.INVALID_INPUT))
_SINGULAR = wp.constant(int(StatusCode.SINGULAR))


@wp.kernel
def solve_forward_dynamics_cuda_kernel(
    packed_params: wp.array2d[wp.float64],
    configuration_offset: int,
    num_dofs: int,
    terms: wp.array2d[wp.float64],
    inertia_only: bool,
    loads: wp.array3d[wp.float64],
    result: wp.array2d[wp.float64],
    status_codes: wp.array[int],
) -> None:
    """Solve for accelerations and propagate the first failure in each world.

    Launch one thread per world after assembly on the same stream. The
    factorization overwrites the inertia entries for that world.

    Args:
        packed_params: Physical parameters, state and applied load.
        configuration_offset: Configuration start adjusted for floating coordinates.
        num_dofs: Generalized velocity width.
        terms: Inertia and compensated load buffers.
        inertia_only: Store only the physical Cholesky factor for response loads.
        loads: Site loads with mass in the last column.
        result: Acceleration destination.
        status_codes: Motion diagnostics in group order.

    Returns:
        None. Write status and accelerations, masking failed rows with NaNs.
    """
    world = wp.tid()
    status = status_codes[world]
    for site in range(loads.shape[0]):
        if loads[site, world, 3 * num_dofs] < wp.float64(0.0):
            status = _INVALID_INPUT
    if inertia_only:
        solved = factor_and_solve(terms, result, world, num_dofs, False)
        if status == 0 and not solved:
            status = _SINGULAR
        status_codes[world] = status
        return
    solved = eval_forward_dynamics(
        terms,
        packed_params,
        world,
        num_dofs,
        configuration_offset + 2 * num_dofs,
        result,
    )
    if status == 0 and not solved:
        status = _SINGULAR
    for j in range(num_dofs):
        if status == 0 and not wp.isfinite(result[world, j]):
            status = _INVALID_INPUT
    status_codes[world] = status
    if status != 0:
        for j in range(num_dofs):
            result[world, j] = wp.float64(wp.nan)
