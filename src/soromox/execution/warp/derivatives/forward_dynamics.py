"""Transfer residual tangents and acceleration adjoints across implicit solves."""

from dataclasses import dataclass

import warp as wp

from .. import commands as submit
from ..mechanics.factors import ForwardDynamicsStage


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
    """Move one vector per world between the scalar derivative instructions and the solve.

    Args:
        slots: Net effort indices, possibly repeated.
        start: First acceleration index.
        reverse: Read acceleration cotangents and accumulate into net efforts.
        scatter: Transfer solved values into the scalar derivative instructions.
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
    submit.launch(
        _transfer_kernel, count, inputs=[*args, False, d, seed], device=device
    )
    stage.factors.solve(seed, solved)
    submit.launch(
        _transfer_kernel, count, inputs=[*args, True, d, solved], device=device
    )
