# ruff: noqa: UP018
"""Reduced joint effort solves on top of retained tree factors."""

from typing import Any

import warp as wp

from ...mechanics.coupling import JointImpedanceModes
from ...status import StatusCode
from ..math.spatial import Vec6d
from .dense import factor_and_solve, solve_dense_load
from .recursive import RecursiveFactors, solve_recursive_load

wp.set_module_options({"enable_backward": False})
_INVALID = wp.constant(int(StatusCode.INVALID_INPUT))
_SINGULAR = wp.constant(int(StatusCode.SINGULAR))


@wp.struct
class JointCouplingFactors:
    """Retain the response of a tree to the joint modes.

    Attributes:
        mode_matrix: Constant joint modes in velocity order.
        mode_accelerations: Local inverse applied to each mode, indexed by mode and world.
        reduced_cholesky_factor: Packed reduced Cholesky factor for each world.
        modal_effort: Per-world scratch for the modal efforts.
    """

    mode_matrix: wp.array2d[wp.float64]
    mode_accelerations: wp.array3d[wp.float64]
    reduced_cholesky_factor: wp.array2d[wp.float64]
    modal_effort: wp.array2d[wp.float64]


@wp.struct
class JointCouplingWorkspace:
    """Bind the coefficients and scratch of a coupled step.

    Attributes:
        modal_spring_coefficients: Modal spring coefficients in velocity order.
        modal_preload: Modal preload at zero position.
        factors: Constant modes and per-world response buffers.
    """

    modal_spring_coefficients: wp.array2d[wp.float64]
    modal_preload: wp.array[wp.float64]
    factors: JointCouplingFactors


def allocate_joint_coupling(
    joint_modes: JointImpedanceModes, num_worlds: int, device: Any
) -> JointCouplingWorkspace:
    """Prepare only the active joint modes.

    Args:
        joint_modes: Static coefficients for this mechanism and step.
        num_worlds: Number of rows sharing this layout.
        device: Warp device for this group.

    Returns:
        Private coupled step storage.
    """
    num_modes, num_dofs = joint_modes.mode_matrix.shape
    joint_coupling = JointCouplingWorkspace()
    joint_coupling.modal_spring_coefficients = wp.array(
        joint_modes.modal_spring_coefficients, dtype=wp.float64, device=device
    )
    joint_coupling.modal_preload = wp.array(
        joint_modes.modal_preload, dtype=wp.float64, device=device
    )
    factors = JointCouplingFactors()
    factors.mode_matrix = wp.array(
        joint_modes.mode_matrix, dtype=wp.float64, device=device
    )
    factors.mode_accelerations = wp.empty(
        (num_modes, num_worlds, num_dofs), dtype=wp.float64, device=device
    )
    factors.reduced_cholesky_factor = wp.empty(
        (num_worlds, num_modes * num_modes), dtype=wp.float64, device=device
    )
    factors.modal_effort = wp.empty(
        (num_worlds, num_modes), dtype=wp.float64, device=device
    )
    joint_coupling.factors = factors
    return joint_coupling


def retain_coupling(factors: JointCouplingFactors) -> JointCouplingFactors:
    """Keep a linearization valid across later steps.

    Args:
        factors: Computed modal responses and reduced factors.

    Returns:
        Independent factors and solve scratch sharing only immutable modes.
    """
    saved = JointCouplingFactors()
    saved.mode_matrix = factors.mode_matrix
    saved.mode_accelerations = wp.clone(factors.mode_accelerations)
    saved.reduced_cholesky_factor = wp.clone(factors.reduced_cholesky_factor)
    saved.modal_effort = wp.empty_like(factors.modal_effort)
    return saved


@wp.func
def _apply_effort(
    factors: JointCouplingFactors, world: int, result: wp.array2d[wp.float64]
) -> int:
    """Add the acceleration induced by the solved joint efforts.

    Args:
        factors: Modal response columns and efforts.
        world: Group row.
        result: Free acceleration overwritten with the coupled result.

    Returns:
        Numerical status of the corrected acceleration.
    """
    for j in range(result.shape[1]):
        value = result[world, j]
        for i in range(factors.mode_matrix.shape[0]):
            value += (
                factors.mode_accelerations[i, world, j] * factors.modal_effort[world, i]
            )
        if not wp.isfinite(value):
            return _INVALID
        result[world, j] = value
    return int(0)


@wp.kernel
def solve_joint_efforts_kernel(
    first_world: int,
    joint_coupling: JointCouplingWorkspace,
    recursive_factors: RecursiveFactors,
    motion_columns: wp.array3d[Vec6d],
    packed_params: wp.array2d[wp.float64],
    configuration_offset: int,
    dt: wp.float64,
    result: wp.array2d[wp.float64],
    status_codes: wp.array[int],
) -> None:
    """Solve for coupled effort without applying stiff spring loads twice.

    Args:
        first_world: First world assigned to this worker.
        joint_coupling: Joint modes and reduced storage.
        recursive_factors: Local factors and load scratch.
        motion_columns: Local motion columns.
        packed_params: Packed mechanical operands.
        configuration_offset: Configuration start aligned with the velocity columns.
        dt: Integration step in seconds.
        result: Free acceleration updated in place.
        status_codes: Per-world solver status.

    Returns:
        None. Retain response columns and reduced factors for derivatives.
    """
    world = first_world + wp.tid()
    if status_codes[world] != 0:
        return
    factors = joint_coupling.factors
    num_modes = factors.mode_matrix.shape[0]
    num_dofs = result.shape[1]
    code = int(0)
    for i in range(num_modes):
        modal_load = joint_coupling.modal_preload[i]
        for j in range(num_dofs):
            u = factors.mode_matrix[i, j]
            factors.mode_accelerations[i, world, j] = u
            modal_load -= (
                joint_coupling.modal_spring_coefficients[i, j]
                * packed_params[world, configuration_offset + j]
            )
            modal_load -= u * (
                packed_params[world, configuration_offset + num_dofs + j] / dt
                + result[world, j]
            )
        factors.modal_effort[world, i] = modal_load
        code = solve_recursive_load(
            recursive_factors, motion_columns, world, factors.mode_accelerations[i]
        )
        if code != 0:
            break
        for k in range(i + 1):
            entry = wp.float64(0.0)
            if k == i:
                entry = wp.float64(1.0)
            for j in range(num_dofs):
                entry += (
                    factors.mode_matrix[k, j] * factors.mode_accelerations[i, world, j]
                )
            factors.reduced_cholesky_factor[world, i * num_modes + k] = entry
    if code == 0:
        if factor_and_solve(
            factors.reduced_cholesky_factor, factors.modal_effort, world, num_modes
        ):
            code = _apply_effort(factors, world, result)
        else:
            code = _SINGULAR
    status_codes[world] = code
    if code != 0:
        for j in range(num_dofs):
            result[world, j] = wp.float64(wp.nan)


@wp.kernel
def solve_coupled_load_kernel(
    recursive_factors: RecursiveFactors,
    motion_columns: wp.array3d[Vec6d],
    factors: JointCouplingFactors,
    generalized_load: wp.array2d[Any],
    result: wp.array2d[wp.float64],
) -> None:
    """Apply the full inverse to a derivative seed using saved factors.

    Args:
        recursive_factors: Local tree factors.
        motion_columns: Saved motion columns.
        factors: Reduced factors and mode responses.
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
    solve_recursive_load(recursive_factors, motion_columns, world, result)
    for i in range(factors.mode_matrix.shape[0]):
        value = wp.float64(0.0)
        for j in range(result.shape[1]):
            value -= factors.mode_matrix[i, j] * result[world, j]
        factors.modal_effort[world, i] = value
    solve_dense_load(factors.reduced_cholesky_factor, factors.modal_effort, world)
    _apply_effort(factors, world, result)
