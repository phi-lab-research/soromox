# ruff: noqa: UP018
"""Save native factors and apply the implicit solve at scalar graph boundaries."""

from dataclasses import dataclass
from typing import Any

import warp as wp

from ..mechanics.recursive import Factors, solve_force_kernel
from ..mechanics.workspace import _Buffers


@wp.kernel(enable_backward=False)
def _solve_force_kernel(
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


def save_factors(group: _Buffers) -> tuple[Any, list[Any]]:
    """Detach the factorization from temporary primal storage.

    Args:
        group: Dense or recursive workspace immediately after a successful solve.

    Returns:
        Symmetric solve kernel and independent operands for later replay.
    """
    if group.factors is None:
        kernel = _solve_force_kernel
        operands = [wp.clone(group.dynamics.terms)]
    else:
        # A later primal can reuse the workspace while this record is live.
        saved = Factors()
        saved.blocks = group.factors.blocks
        saved.sources = group.factors.sources
        saved.diagonal = wp.clone(group.factors.diagonal)
        saved.coupling = wp.clone(group.factors.coupling)
        saved.load = wp.empty_like(group.factors.load)
        kernel = solve_force_kernel
        operands = [saved, wp.clone(group.path.columns)]
    return kernel, operands


@dataclass(frozen=True)
class SavedSolve:
    """One trial acceleration and its matching inverse inertia action."""

    acceleration: wp.array
    kernel: Any
    operands: list[Any]

    @classmethod
    def capture(cls, group: _Buffers) -> "SavedSolve":
        """Keep a stage alive across workspace reuse.

        Args:
            group: Primal storage for this model group.

        Returns:
            Private acceleration and factors in double precision.
        """
        return cls(wp.clone(group.result), *save_factors(group))


@dataclass(frozen=True)
class SolveBoundary:
    """First acceleration slot and the slots of applied minus required effort."""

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


def replay_solve(
    stage: SavedSolve, boundary: SolveBoundary, d: wp.array, reverse: bool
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
