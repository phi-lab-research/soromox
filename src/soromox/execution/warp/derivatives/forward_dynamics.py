# ruff: noqa: UP018
"""Save native factors and apply the implicit solve at scalar graph boundaries."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import warp as wp

from ...mechanics import serial as s
from ...mechanics.blocks import elimination_schedule
from ..math.expressions.graph import Scalar
from ..mechanics.recursive import RecursiveFactors, solve_recursive_inertia_kernel
from ..mechanics.workspace import _Buffers


@wp.kernel(enable_backward=False)
def _solve_dense_inertia_kernel(
    factor: wp.array2d[wp.float64],
    seed: wp.array2d[Any],
    result: wp.array2d[wp.float64],
) -> None:
    """Apply the inverse inertia using the primal Cholesky factor.

    Launch one thread per world. Each thread performs both triangular
    solves in its own result row. The factor is read only and must be
    ready on this stream. Symmetry permits the same solve in both directions.

    Args:
        factor: One lower triangle per world in the original terms layout.
        seed: Force direction or acceleration cotangent.
        result: Double precision work array for triangular substitution.

    Returns:
        None. Write each solution to its row of result.
    """
    world = wp.tid()
    width = result.shape[1]
    for i in range(width):
        rhs = wp.float64(seed[world % seed.shape[0], i])
        for j in range(i):
            rhs -= factor[world, i * width + j] * result[world, j]
        result[world, i] = rhs / factor[world, i * width + i]
    for k in range(width):
        i = width - 1 - k
        rhs = result[world, i]
        for j in range(i + 1, width):
            rhs -= factor[world, j * width + i] * result[world, j]
        result[world, i] = rhs / factor[world, i * width + i]


def save_inertia_factors(group: _Buffers) -> tuple[Any, list[Any]]:
    """Detach the factorization from temporary primal storage.

    Args:
        group: Dense or recursive workspace immediately after a successful solve.

    Returns:
        Symmetric solve kernel and independent operands for later replay.
    """
    if group.factors is None:
        kernel = _solve_dense_inertia_kernel
        operands = [wp.clone(group.dynamics.terms)]
    else:
        # A later primal can reuse the workspace while this record is live.
        saved = RecursiveFactors()
        saved.blocks = group.factors.blocks
        saved.sources = group.factors.sources
        saved.diagonal = wp.clone(group.factors.diagonal)
        saved.coupling = wp.clone(group.factors.coupling)
        saved.load = wp.empty_like(group.factors.load)
        kernel = solve_recursive_inertia_kernel
        operands = [saved, wp.clone(group.path.columns)]
    return kernel, operands


@dataclass(frozen=True)
class ForwardDynamicsStage:
    """Retain one trial acceleration and its inertia factors for mixed derivatives.

    Attributes:
        acceleration: Private copy of the primal acceleration in velocity order.
        kernel: Native solve for the selected dynamics method.
        operands: Retained factor arrays and workspace used only by this record.
    """

    acceleration: wp.array
    kernel: Any
    operands: list[Any]

    @classmethod
    def capture(cls, group: _Buffers) -> "ForwardDynamicsStage":
        """Copy one forward dynamics stage before its workspace is reused.

        Args:
            group: Primal storage for this model group.

        Returns:
            Private acceleration and factors in double precision.
        """
        return cls(wp.clone(group.result), *save_inertia_factors(group))


@dataclass(frozen=True)
class ImplicitSolveSlots:
    """Connect a scalar residual to the corresponding numerical solve.

    Attributes:
        output: First scalar slot of the acceleration.
        residual: Slot indices for applied minus required effort.
    """

    output: int
    residual: wp.array


@wp.kernel(enable_backward=False)
def _transfer_kernel(
    slots: wp.array[int],
    start: int,
    reverse: bool,
    scatter: bool,
    d: wp.array2d[wp.float64],
    vector: wp.array2d[wp.float64],
) -> None:
    """Move one vector per world between the scalar program and the solve.

    Args:
        slots: Net effort indices, possibly repeated.
        start: First acceleration index.
        reverse: Read acceleration cotangents and accumulate into net efforts.
        scatter: Transfer solved values into the scalar program.
        d: Scalar tangent or adjoint table.
        vector: Seed or solved vector.

    Returns:
        None. One thread owns a world so repeated adjoint slots accumulate safely.
    """
    w = wp.tid()
    for j in range(slots.shape[0]):
        if not scatter:
            vector[w, j] = d[w, wp.where(reverse, start + j, slots[j])]
        elif reverse:
            d[w, slots[j]] += vector[w, j]
        else:
            d[w, start + j] = vector[w, j]


def apply_inverse_inertia(
    stage: ForwardDynamicsStage,
    boundary: ImplicitSolveSlots,
    d: wp.array,
    reverse: bool,
) -> None:
    """Apply M inverse to a net effort tangent or an acceleration adjoint.

    Args:
        stage: Captured numerical factors.
        boundary: Compiled effort and acceleration indices.
        d: Scalar tangent or adjoint storage.
        reverse: Propagate an adjoint toward earlier stages.

    Returns:
        None. Populate the next instruction range without replaying elimination.
    """
    seed = wp.empty_like(stage.acceleration)
    solved = wp.empty_like(seed)
    device = d.device
    count = d.shape[0]
    args = [boundary.residual, boundary.output, reverse]
    wp.launch(_transfer_kernel, count, inputs=[*args, False, d, seed], device=device)
    wp.launch(
        stage.kernel,
        count,
        inputs=[*stage.operands, seed],
        outputs=[solved],
        device=device,
    )
    wp.launch(_transfer_kernel, count, inputs=[*args, True, d, solved], device=device)


def record_linear_solve(matrix: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Record elimination and back substitution on private copies.

    Args:
        matrix: Positive definite inertia of a block or dense system.
        rhs: One force vector or several right hand sides as columns.

    Returns:
        Solutions with the same shape as the right hand sides.
    """
    a, b = matrix.copy(), rhs.copy()
    for i in range(len(b)):
        for j in range(i + 1, len(b)):
            ratio = a[j, i] / a[i, i]
            b[j] -= ratio * b[i]
            a[j, i + 1 :] -= a[i, i + 1 :] * ratio
    for i in reversed(range(len(b))):
        b[i] = (b[i] - a[i, i + 1 :] @ b[i + 1 :]) / a[i, i]
    return b


def _spatial_inertia(
    position: np.ndarray, mass: Scalar, tensor: np.ndarray
) -> np.ndarray:
    """Shift the central inertia to the world origin for block projection.

    Args:
        position: Center of mass in world coordinates.
        mass: Sample or body mass.
        tensor: Rotational inertia at the center in world axes.

    Returns:
        Symmetric spatial inertia in angular, linear order.
    """
    x, y, z = position
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]], object)
    moment = skew * mass
    inertia = np.zeros((6, 6), object)
    inertia[:3, :3] = tensor + skew.T @ moment
    inertia[:3, 3:] = moment
    inertia[3:, :3] = moment.T
    np.fill_diagonal(inertia[3:, 3:], mass)
    return inertia


def record_block_elimination(
    path: s.Traversal,
    columns: dict[int, np.ndarray],
    sites: list[tuple[np.ndarray, Scalar, np.ndarray]],
    armature: np.ndarray,
    rhs: np.ndarray,
) -> np.ndarray:
    """Record block elimination explicitly for the autodiff policy.

    Args:
        path: Traversal in parent order.
        columns: World motion columns of each local increment.
        sites: Mass centers, masses and tensors in world axes.
        armature: Diagonal joint inertia.
        rhs: Applied effort less bias and passive loads.

    Returns:
        Acceleration reconstructed from each local solve.
    """
    schedule = elimination_schedule(path)
    # Motion columns accumulate within a cell and across clipped cells that
    # share an entrance. Fixed transforms preserve world screws.
    for node, previous, shift, width in schedule.prefixes:
        old = columns[previous]
        merged = np.zeros((6, max(old.shape[1], shift + width)), object)
        merged[:, : old.shape[1]] = old
        merged[:, shift : shift + width] += columns[node]
        columns[node] = merged
    # The schedule is topological. Record each child before its parent,
    # once per program, independently of the number of worlds.
    condensed = {}
    recovery = {}
    for i in reversed(range(len(schedule.blocks))):
        first, stop, parent, _, begin, end = schedule.blocks[i]
        width = stop - first
        local_inertia = np.diag(armature[first:stop])
        local_load = rhs[first:stop].copy()
        boundary_inertia = np.zeros((6, 6), object)
        boundary_load = np.zeros(6, object)
        coupling = np.zeros((6, width), object)
        for node, site, child in schedule.sources[begin:end]:
            motion = columns[node]
            # Clipped cells may use only a prefix of the merged block.
            active = slice(0, motion.shape[1])
            if site >= 0:
                inertia = _spatial_inertia(*sites[site])
            else:
                inertia, force = condensed.pop(child)
                local_load[active] += motion.T @ force
                boundary_load += force
            # The boundary part of the projection is the identity. Only
            # multiply the local columns and reuse their inertia action.
            projected = inertia @ motion
            local_inertia[active, active] += motion.T @ projected
            if parent >= 0:
                boundary_inertia += inertia
                coupling[:, active] += projected
        if parent < 0:
            recovery[i] = record_linear_solve(local_inertia, local_load)
            continue
        solved = record_linear_solve(
            local_inertia, np.column_stack((coupling.T, local_load))
        )
        recovery[i] = solved
        condensed[i] = (
            boundary_inertia - coupling @ solved[:, :6],
            boundary_load - coupling @ solved[:, 6],
        )
    result = np.empty_like(rhs)
    bases = []
    for i, (first, stop, parent, attach, _, _) in enumerate(schedule.blocks):
        if parent < 0:
            bases.append(np.zeros(6, object))
            result[first:stop] = recovery[i]
            continue
        start = schedule.blocks[parent, 0]
        motion = columns[attach]
        base = bases[parent] + motion @ result[start : start + motion.shape[1]]
        bases.append(base)
        result[first:stop] = recovery[i][:, 6] - recovery[i][:, :6] @ base
    return result
