# ruff: noqa: UP018
"""Reduced joint effort solves on top of retained tree factors."""

from typing import Any

import warp as wp

from ...mechanics.coupling import JointCoupling
from ...status import StatusCode
from ..math.spatial import Vec6d
from .dense import factor_and_solve, solve_dense_load
from .recursive import RecursiveFactors, solve_recursive_load

wp.set_module_options({"enable_backward": False})
_INVALID = wp.constant(int(StatusCode.INVALID_INPUT))
_SINGULAR = wp.constant(int(StatusCode.SINGULAR))


@wp.struct
class CouplingFactors:
    """Retain the response of a tree to the joint modes.

    Attributes:
        modes: Constant joint modes in velocity order.
        response: Local inverse applied to each mode, indexed by mode and world.
        lower: Packed reduced Cholesky factor for each world.
        effort: Per-world scratch for the modal efforts.
    """

    modes: wp.array2d[wp.float64]
    response: wp.array3d[wp.float64]
    lower: wp.array2d[wp.float64]
    effort: wp.array2d[wp.float64]


@wp.struct
class CoupledJoints:
    """Bind the coefficients and scratch of a coupled step.

    Attributes:
        elastic: Modal spring coefficients in velocity order.
        preload: Modal preload at zero position.
        factors: Constant modes and per-world response buffers.
    """

    elastic: wp.array2d[wp.float64]
    preload: wp.array[wp.float64]
    factors: CouplingFactors


def allocate_coupling(
    coupling: JointCoupling, num_worlds: int, device: Any
) -> CoupledJoints:
    """Prepare only the active joint modes.

    Args:
        coupling: Static coefficients for this mechanism and step.
        num_worlds: Number of rows sharing this layout.
        device: Warp device for this group.

    Returns:
        Private coupled step storage.
    """
    rank, width = coupling.modes.shape
    data = CoupledJoints()
    data.elastic = wp.array(coupling.elastic, dtype=wp.float64, device=device)
    data.preload = wp.array(coupling.preload, dtype=wp.float64, device=device)
    factors = CouplingFactors()
    factors.modes = wp.array(coupling.modes, dtype=wp.float64, device=device)
    factors.response = wp.empty(
        (rank, num_worlds, width), dtype=wp.float64, device=device
    )
    factors.lower = wp.empty((num_worlds, rank * rank), dtype=wp.float64, device=device)
    factors.effort = wp.empty((num_worlds, rank), dtype=wp.float64, device=device)
    data.factors = factors
    return data


def retain_coupling(factors: CouplingFactors) -> CouplingFactors:
    """Keep a linearization valid across later steps.

    Args:
        factors: Computed modal responses and reduced factors.

    Returns:
        Independent factors and solve scratch sharing only immutable modes.
    """
    saved = CouplingFactors()
    saved.modes = factors.modes
    saved.response = wp.clone(factors.response)
    saved.lower = wp.clone(factors.lower)
    saved.effort = wp.empty_like(factors.effort)
    return saved


@wp.func
def _apply_effort(
    factors: CouplingFactors, world: int, result: wp.array2d[wp.float64]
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
        for i in range(factors.modes.shape[0]):
            value += factors.response[i, world, j] * factors.effort[world, i]
        if not wp.isfinite(value):
            return _INVALID
        result[world, j] = value
    return int(0)


@wp.kernel
def solve_joint_efforts_kernel(
    first: int,
    data: CoupledJoints,
    tree: RecursiveFactors,
    columns: wp.array3d[Vec6d],
    params: wp.array2d[wp.float64],
    offset: int,
    dt: wp.float64,
    result: wp.array2d[wp.float64],
    codes: wp.array[int],
) -> None:
    """Solve for coupled effort without applying stiff spring loads twice.

    Args:
        first: First world assigned to this worker.
        data: Joint modes and reduced storage.
        tree: Local factors and load scratch.
        columns: Local motion columns.
        params: Packed mechanical operands.
        offset: Configuration start aligned with the velocity columns.
        dt: Integration step in seconds.
        result: Free acceleration updated in place.
        codes: Per-world solver status.

    Returns:
        None. Retain response columns and reduced factors for derivatives.
    """
    world = first + wp.tid()
    if codes[world] != 0:
        return
    factors = data.factors
    rank = factors.modes.shape[0]
    width = result.shape[1]
    code = int(0)
    for i in range(rank):
        drive = data.preload[i]
        for j in range(width):
            u = factors.modes[i, j]
            factors.response[i, world, j] = u
            drive -= data.elastic[i, j] * params[world, offset + j]
            drive -= u * (params[world, offset + width + j] / dt + result[world, j])
        factors.effort[world, i] = drive
        code = solve_recursive_load(tree, columns, world, factors.response[i])
        if code != 0:
            break
        for k in range(i + 1):
            entry = wp.float64(0.0)
            if k == i:
                entry = wp.float64(1.0)
            for j in range(width):
                entry += factors.modes[k, j] * factors.response[i, world, j]
            factors.lower[world, i * rank + k] = entry
    if code == 0:
        if factor_and_solve(factors.lower, factors.effort, world, rank):
            code = _apply_effort(factors, world, result)
        else:
            code = _SINGULAR
    codes[world] = code
    if code != 0:
        for j in range(width):
            result[world, j] = wp.float64(wp.nan)


@wp.kernel
def solve_coupled_load_kernel(
    tree: RecursiveFactors,
    columns: wp.array3d[Vec6d],
    factors: CouplingFactors,
    seed: wp.array2d[Any],
    result: wp.array2d[wp.float64],
) -> None:
    """Apply the full inverse to a derivative seed using saved factors.

    Args:
        tree: Local tree factors.
        columns: Saved motion columns.
        factors: Reduced factors and mode responses.
        seed: Generalized load or adjoint, shared or per world.
        result: Independent solution storage.

    Returns:
        None. Write one solution per world.
    """
    world = wp.tid()
    for j in range(result.shape[1]):
        result[world, j] = wp.float64(seed[world % seed.shape[0], j])
    solve_recursive_load(tree, columns, world, result)
    for i in range(factors.modes.shape[0]):
        value = wp.float64(0.0)
        for j in range(result.shape[1]):
            value -= factors.modes[i, j] * result[world, j]
        factors.effort[world, i] = value
    solve_dense_load(factors.lower, factors.effort, world)
    _apply_effort(factors, world, result)
