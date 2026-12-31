# ruff: noqa: UP018
"""Warp CUDA kernels for coordinate impedance."""

from typing import Any

import warp as wp

from ....math.spatial import Vec6d
from ...coordinate_impedance import (
    CoordinateImpedanceWorkspace,
    _solve_impedance_efforts,
)
from ...recursive import (
    solve_recursive_load,
)

wp.set_module_options({"enable_backward": False})


@wp.func
def _direction_vectors(
    workspace: CoordinateImpedanceWorkspace, boundary: wp.array2d[Any]
) -> wp.array3d[Any]:
    """Select scratch matching the parent motion type at compilation.

    Args:
        workspace: Independent impedance directions.
        boundary: Wrench storage from the factorization.

    Returns:
        Scratch indexed by direction, world and block.
    """
    if wp.static(len(boundary.dtype) == 3):
        return workspace.planar_direction_boundary_vectors
    else:
        return workspace.direction_boundary_vectors


@wp.kernel
def solve_impedance_directions_cuda_kernel(
    recursive_factors: Any,
    motion_columns: wp.array3d[Vec6d],
    dynamics_status_codes: wp.array[int],
    impedance_workspace: CoordinateImpedanceWorkspace,
) -> None:
    """Solve for the local acceleration induced by each impedance direction.

    Args:
        recursive_factors: Elimination factors shared by all directions.
        motion_columns: Local motion columns for every world.
        dynamics_status_codes: Skip worlds where the free acceleration solve failed.
        impedance_workspace: Direction loads, private scratch and acceleration columns.

    Returns:
        None. Store the accelerations and a status code per direction and world.
    """
    vectors = _direction_vectors(
        impedance_workspace, recursive_factors.boundary_vectors
    )
    direction, world = wp.tid()
    if dynamics_status_codes[world] != 0:
        return
    factors = impedance_workspace.factors
    acceleration = factors.impedance_accelerations[direction]
    for j in range(factors.impedance_factor.shape[1]):
        acceleration[world, j] = factors.impedance_factor[direction, j]
    impedance_workspace.direction_status_codes[direction, world] = solve_recursive_load(
        recursive_factors,
        motion_columns,
        world,
        vectors[direction],
        acceleration,
    )


@wp.kernel
def solve_impedance_efforts_cuda_kernel(
    first_world: int,
    impedance_workspace: CoordinateImpedanceWorkspace,
    recursive_factors: Any,
    motion_columns: wp.array3d[Vec6d],
    packed_params: wp.array2d[wp.float64],
    configuration_offset: int,
    dt: wp.float64,
    result: wp.array2d[wp.float64],
    status_codes: wp.array[int],
) -> None:
    """Apply the coordinate impedance correction after the CUDA tree solve.

    Args:
        first_world: First world assigned to this worker.
        impedance_workspace: Impedance directions and reduced storage.
        recursive_factors: Local factors and load scratch.
        motion_columns: Local motion columns.
        packed_params: Packed mechanical operands.
        configuration_offset: Configuration start aligned with the velocity columns.
        dt: Integration step in seconds.
        result: Free acceleration updated in place.
        status_codes: Per-world solver status.

    Returns:
        None. Retain acceleration columns and reduced factors for derivatives.
    """
    _solve_impedance_efforts(
        first_world + wp.tid(),
        impedance_workspace,
        recursive_factors,
        motion_columns,
        packed_params,
        configuration_offset,
        dt,
        result,
        status_codes,
    )
