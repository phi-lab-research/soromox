# ruff: noqa: UP018
"""Solve a dense system after all entries have been assembled."""

from pathlib import Path

import warp as wp

from .....status import StatusCode
from ....scheduling.cuda.ranges import lanes_per_world

wp.set_module_options({"enable_backward": False})
_CHOLESKY = Path(__file__).with_suffix(".cuh").read_text(encoding="utf-8")


def dense_threads_per_world(num_dofs: int) -> int:
    """Choose the lanes needed for one panel of a dense CUDA system.

    Args:
        num_dofs: Positive dimension of the inertia matrix.

    Returns:
        The smallest power of two covering one row per lane, capped at
        one warp. Larger systems advance in successive panels.
    """
    return lanes_per_world(num_dofs)


@wp.func_native(
    f"constexpr int invalid_input = {int(StatusCode.INVALID_INPUT)};\n"
    f"constexpr int singular = {int(StatusCode.SINGULAR)};\n" + _CHOLESKY
)
def factor_dense_cuda(
    world: int,
    packed_params: wp.array2d[wp.float64],
    configuration_offset: int,
    num_dofs: int,
    threads_per_world: int,
    terms: wp.array2d[wp.float64],
    inertia_only: bool,
    loads: wp.array3d[wp.float64],
    result: wp.array2d[wp.float64],
    status_codes: wp.array[int],
) -> None:
    """Solve for accelerations and propagate the first failure in each world.

    Each group uses independent rows of shared memory and synchronizes
    only its own lanes. The factor overwrites the lower inertia triangle.

    Args:
        world: Local model row shared by the group.
        packed_params: Physical parameters, state and applied load.
        configuration_offset: Configuration start adjusted for floating coordinates.
        num_dofs: Generalized velocity width.
        threads_per_world: Power of two lanes assigned to one dense system.
        terms: Inertia and compensated load buffers.
        inertia_only: Store only the physical Cholesky factor for response loads.
        loads: Site loads with mass in the last column.
        result: Acceleration destination.
        status_codes: Motion diagnostics in group order.

    Returns:
        None. Write status and accelerations, masking failed rows with NaNs.
    """
    ...


@wp.kernel
def solve_forward_dynamics_cuda_kernel(
    packed_params: wp.array2d[wp.float64],
    configuration_offset: int,
    num_dofs: int,
    threads_per_world: int,
    terms: wp.array2d[wp.float64],
    inertia_only: bool,
    loads: wp.array3d[wp.float64],
    result: wp.array2d[wp.float64],
    status_codes: wp.array[int],
) -> None:
    """Solve for accelerations and propagate the first failure in each world.

    Launch exactly 32 threads per block and one group per world. Smaller
    systems share a warp without sharing pivots, loads or diagnostics.

    Args:
        packed_params: Physical parameters, state and applied load.
        configuration_offset: Configuration start adjusted for floating coordinates.
        num_dofs: Generalized velocity width.
        threads_per_world: Power of two lanes assigned to one dense system.
        terms: Inertia and compensated load buffers.
        inertia_only: Store only the physical Cholesky factor for response loads.
        loads: Site loads with mass in the last column.
        result: Acceleration destination.
        status_codes: Motion diagnostics in group order.

    Returns:
        None. Write status and accelerations, masking failed rows with NaNs.
    """
    factor_dense_cuda(
        wp.tid() // threads_per_world,
        packed_params,
        configuration_offset,
        num_dofs,
        threads_per_world,
        terms,
        inertia_only,
        loads,
        result,
        status_codes,
    )
