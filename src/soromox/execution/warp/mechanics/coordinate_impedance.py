# ruff: noqa: UP018
"""Reduced impedance effort solves on top of retained tree factors."""

from typing import Any

import warp as wp

from ...mechanics.coordinate_impedance import CoordinateImpedanceDecomposition
from ...status import StatusCode
from ..math.spatial import Vec6d
from .assembly import DynamicsWorkspace
from .dense import factor_and_solve, solve_dense_load
from .kinematics import MotionWorkspace
from .recursive import (
    RecursiveFactors,
    solve_recursive_dynamics,
    solve_recursive_load,
)

wp.set_module_options({"enable_backward": False})
_INVALID = wp.constant(int(StatusCode.INVALID_INPUT))
_SINGULAR = wp.constant(int(StatusCode.SINGULAR))


@wp.struct
class CoordinateImpedanceFactors:
    """Store the reduced impedance solve and its acceleration columns.

    Attributes:
        impedance_factor: Constant impedance directions in velocity order.
        impedance_accelerations: Columns of M_local⁻¹ Uᵀ in (direction, world, dof) order.
        reduced_cholesky_factor: Packed reduced Cholesky factor for each world.
        projected_effort: Per-world scratch for the projected efforts.
    """

    impedance_factor: wp.array2d[wp.float64]
    impedance_accelerations: wp.array3d[wp.float64]
    reduced_cholesky_factor: wp.array2d[wp.float64]
    projected_effort: wp.array2d[wp.float64]


@wp.struct
class CoordinateImpedanceWorkspace:
    """Bind the coefficients and scratch of a coupled step.

    Attributes:
        projected_spring_coefficients: Projected spring coefficients in velocity order.
        projected_preload: Projected preload at zero position.
        factors: Constant directions and per-world acceleration buffers.
        direction_boundary_vectors: Independent boundary vectors for parallel CUDA solves.
        direction_status_codes: Numerical status for each load and world.
    """

    projected_spring_coefficients: wp.array2d[wp.float64]
    projected_preload: wp.array[wp.float64]
    factors: CoordinateImpedanceFactors
    direction_boundary_vectors: wp.array3d[Vec6d]
    direction_status_codes: wp.array2d[int]


def allocate_impedance_workspace(
    impedance_decomposition: CoordinateImpedanceDecomposition,
    num_worlds: int,
    num_blocks: int,
    device: Any,
) -> CoordinateImpedanceWorkspace:
    """Prepare only the active impedance directions.

    Args:
        impedance_decomposition: Static coefficients for this mechanism and step.
        num_worlds: Number of rows sharing this layout.
        num_blocks: Number of eliminated blocks per load.
        device: Warp device for this group.

    Returns:
        Private coupled step storage.
    """
    impedance_rank, num_dofs = impedance_decomposition.impedance_factor.shape
    impedance_workspace = CoordinateImpedanceWorkspace()
    impedance_workspace.projected_spring_coefficients = wp.array(
        impedance_decomposition.projected_spring_coefficients,
        dtype=wp.float64,
        device=device,
    )
    impedance_workspace.projected_preload = wp.array(
        impedance_decomposition.projected_preload, dtype=wp.float64, device=device
    )
    factors = CoordinateImpedanceFactors()
    factors.impedance_factor = wp.array(
        impedance_decomposition.impedance_factor, dtype=wp.float64, device=device
    )
    factors.impedance_accelerations = wp.empty(
        (impedance_rank, num_worlds, num_dofs), dtype=wp.float64, device=device
    )
    factors.reduced_cholesky_factor = wp.empty(
        (num_worlds, impedance_rank * impedance_rank), dtype=wp.float64, device=device
    )
    factors.projected_effort = wp.empty(
        (num_worlds, impedance_rank), dtype=wp.float64, device=device
    )
    if device.is_cuda and impedance_rank > 1:
        impedance_workspace.direction_boundary_vectors = wp.empty(
            (impedance_rank, num_worlds, num_blocks), dtype=Vec6d, device=device
        )
        impedance_workspace.direction_status_codes = wp.empty(
            (impedance_rank, num_worlds), dtype=int, device=device
        )
    impedance_workspace.factors = factors
    return impedance_workspace


def retain_impedance_factors(
    factors: CoordinateImpedanceFactors,
) -> CoordinateImpedanceFactors:
    """Keep a linearization valid across later steps.

    Args:
        factors: Computed acceleration columns and reduced factors.

    Returns:
        Independent factors and solve scratch sharing only immutable directions.
    """
    saved = CoordinateImpedanceFactors()
    saved.impedance_factor = factors.impedance_factor
    saved.impedance_accelerations = wp.clone(factors.impedance_accelerations)
    saved.reduced_cholesky_factor = wp.clone(factors.reduced_cholesky_factor)
    saved.projected_effort = wp.empty_like(factors.projected_effort)
    return saved


@wp.func
def _add_impedance_acceleration(
    factors: CoordinateImpedanceFactors,
    world: int,
    projected_effort: wp.array2d[wp.float64],
    acceleration: wp.array2d[wp.float64],
) -> int:
    """Add the acceleration induced by the solved impedance efforts.

    Args:
        factors: Projected acceleration columns and efforts.
        world: Group row.
        projected_effort: Solved effort per impedance direction.
        acceleration: Free acceleration overwritten with the coupled acceleration.

    Returns:
        Numerical status of the corrected acceleration.
    """
    for j in range(acceleration.shape[1]):
        value = acceleration[world, j]
        for i in range(factors.impedance_factor.shape[0]):
            value += (
                factors.impedance_accelerations[i, world, j]
                * projected_effort[world, i]
            )
        if not wp.isfinite(value):
            return _INVALID
        acceleration[world, j] = value
    return int(0)


@wp.kernel
def solve_impedance_directions_cuda_kernel(
    recursive_factors: RecursiveFactors,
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
        impedance_workspace.direction_boundary_vectors[direction],
        acceleration,
    )


@wp.func
def _solve_impedance_efforts(
    world: int,
    impedance_workspace: CoordinateImpedanceWorkspace,
    recursive_factors: RecursiveFactors,
    motion_columns: wp.array3d[Vec6d],
    packed_params: wp.array2d[wp.float64],
    configuration_offset: int,
    dt: wp.float64,
    result: wp.array2d[wp.float64],
    status_codes: wp.array[int],
) -> None:
    """Solve coupled efforts for the fused CPU step or the CUDA correction.

    Args:
        world: Packed row to correct.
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
    if status_codes[world] != 0:
        return
    factors = impedance_workspace.factors
    impedance_rank = factors.impedance_factor.shape[0]
    num_dofs = result.shape[1]
    code = int(0)
    for i in range(impedance_rank):
        projected_load = impedance_workspace.projected_preload[i]
        for j in range(num_dofs):
            u = factors.impedance_factor[i, j]
            if impedance_workspace.direction_status_codes.shape[0] == 0:
                factors.impedance_accelerations[i, world, j] = u
            projected_load -= (
                impedance_workspace.projected_spring_coefficients[i, j]
                * packed_params[world, configuration_offset + j]
            )
            projected_load -= u * (
                packed_params[world, configuration_offset + num_dofs + j] / dt
                + result[world, j]
            )
        factors.projected_effort[world, i] = projected_load
        if impedance_workspace.direction_status_codes.shape[0] != 0:
            code = impedance_workspace.direction_status_codes[i, world]
        else:
            code = solve_recursive_load(
                recursive_factors,
                motion_columns,
                world,
                recursive_factors.boundary_vectors,
                factors.impedance_accelerations[i],
            )
        if code != 0:
            break
        for k in range(i + 1):
            entry = wp.float64(0.0)
            if k == i:
                entry = wp.float64(1.0)
            for j in range(num_dofs):
                entry += (
                    factors.impedance_factor[k, j]
                    * factors.impedance_accelerations[i, world, j]
                )
            factors.reduced_cholesky_factor[world, i * impedance_rank + k] = entry
    if code == 0:
        if factor_and_solve(
            factors.reduced_cholesky_factor,
            factors.projected_effort,
            world,
            impedance_rank,
        ):
            code = _add_impedance_acceleration(
                factors, world, factors.projected_effort, result
            )
        else:
            code = _SINGULAR
    status_codes[world] = code
    if code != 0:
        for j in range(num_dofs):
            result[world, j] = wp.float64(wp.nan)


@wp.kernel
def solve_impedance_efforts_cuda_kernel(
    first_world: int,
    impedance_workspace: CoordinateImpedanceWorkspace,
    recursive_factors: RecursiveFactors,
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


# Keep the fused CPU traversal out of the CUDA coordinate impedance module.
@wp.kernel(module="unique", enable_backward=False)
def forward_dynamics_with_impedance_cpu_kernel(
    first_world: int,
    packed_params: wp.array2d[wp.float64],
    configuration_offset: int,
    num_dofs: int,
    motion_workspace: MotionWorkspace,
    dynamics_workspace: DynamicsWorkspace,
    factors: RecursiveFactors,
    impedance_workspace: CoordinateImpedanceWorkspace,
    result: wp.array2d[wp.float64],
    status_codes: wp.array[int],
) -> None:
    """Solve the tree and its coordinate impedance in one CPU worker dispatch.

    Args:
        first_world: First packed row assigned to this launch.
        packed_params: Packed fields, configuration, velocity and total effort.
        configuration_offset: Start of the velocity aligned configuration slice.
        num_dofs: Generalized velocity width.
        motion_workspace: Local motion increments and world poses.
        dynamics_workspace: Mass descriptors, passive effort and armature.
        factors: Elimination order and reusable factors.
        impedance_workspace: Impedance directions and reduced solve buffers.
        result: Corrected acceleration buffer.
        status_codes: Per-world status.

    Returns:
        None. Factor each local inertia with reverse LDL elimination. A
        nonpositive pivot fails even when the applied load vanishes.
    """
    world = first_world + wp.tid()
    solve_recursive_dynamics(
        world,
        packed_params,
        configuration_offset,
        num_dofs,
        motion_workspace,
        dynamics_workspace,
        factors,
        result,
        status_codes,
    )
    _solve_impedance_efforts(
        world,
        impedance_workspace,
        factors,
        motion_workspace.motion_columns,
        packed_params,
        configuration_offset,
        dynamics_workspace.dt,
        result,
        status_codes,
    )


@wp.func
def apply_impedance_acceleration_correction(
    factors: CoordinateImpedanceFactors,
    world: int,
    projected_effort: wp.array2d[wp.float64],
    acceleration: wp.array2d[wp.float64],
) -> None:
    """Subtract the acceleration due to the coupled impedance of a load.

    For local solution a and impedance directions U, solve
    (I + U M_local⁻¹ Uᵀ) e = -U a and add M_local⁻¹ Uᵀ e to a.

    Args:
        factors: Retained impedance directions and reduced Cholesky factor.
        world: Local world row.
        projected_effort: Scratch for the reduced effort solve.
        acceleration: Local acceleration overwritten by the coupled acceleration.

    Returns:
        None. Accumulate the coupled correction in place.
    """
    for i in range(factors.impedance_factor.shape[0]):
        value = wp.float64(0.0)
        for j in range(acceleration.shape[1]):
            value -= factors.impedance_factor[i, j] * acceleration[world, j]
        projected_effort[world, i] = value
    solve_dense_load(factors.reduced_cholesky_factor, world, projected_effort)
    _add_impedance_acceleration(factors, world, projected_effort, acceleration)


@wp.kernel
def solve_impedance_load_kernel(
    recursive_factors: RecursiveFactors,
    motion_columns: wp.array3d[Vec6d],
    factors: CoordinateImpedanceFactors,
    generalized_load: wp.array2d[Any],
    result: wp.array2d[wp.float64],
) -> None:
    """Apply the saved inverse to a derivative load on CPU or CUDA.

    Args:
        recursive_factors: Local tree factors.
        motion_columns: Saved motion columns.
        factors: Reduced factors and accelerations for impedance directions.
        generalized_load: Generalized load or adjoint, shared or per world.
        result: Independent solution storage.

    Returns:
        None. Write one solution per world.
    """
    world = wp.tid()
    for j in range(result.shape[1]):
        result[world, j] = wp.float64(
            generalized_load[world % generalized_load.shape[0], j]
        )
    solve_recursive_load(
        recursive_factors,
        motion_columns,
        world,
        recursive_factors.boundary_vectors,
        result,
    )
    apply_impedance_acceleration_correction(
        factors, world, factors.projected_effort, result
    )
