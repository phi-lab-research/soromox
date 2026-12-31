"""Transfer residual tangents and acceleration adjoints across implicit solves."""

from dataclasses import dataclass

import warp as wp

from ..mechanics.inertia_solve import ForwardDynamicsStage
from ..scheduling import commands as submit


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
    is_reverse: bool,
    scatter: bool,
    derivative_values: wp.array2d[wp.float64],
    vector: wp.array2d[wp.float64],
) -> None:
    """Move one vector per world between the scalar derivative instructions and the solve.

    Args:
        slots: Net effort indices, possibly repeated.
        start: First acceleration index.
        is_reverse: Read acceleration cotangents and accumulate into net efforts.
        scatter: Transfer solved values into the scalar derivative instructions.
        derivative_values: Scalar tangent or adjoint table.
        vector: Seed or solved vector.

    Returns:
        None. One thread owns a world so repeated adjoint slots accumulate safely.
    """
    w = wp.tid()
    for j in range(slots.shape[0]):
        if not scatter:
            vector[w, j] = derivative_values[
                w, wp.where(is_reverse, start + j, slots[j])
            ]
        elif is_reverse:
            derivative_values[w, slots[j]] += vector[w, j]
        else:
            derivative_values[w, start + j] = vector[w, j]


def solve_with_dynamics_factors(
    stage: ForwardDynamicsStage,
    boundary: ImplicitSolveSlots,
    derivative_values: wp.array,
    is_reverse: bool,
) -> None:
    """Apply the inverse effective inertia to a net effort tangent or an acceleration adjoint.

    Args:
        stage: Captured numerical factors.
        boundary: Compiled effort and acceleration indices.
        derivative_values: Scalar tangent or adjoint storage.
        is_reverse: Propagate an adjoint toward earlier stages.

    Returns:
        None. Populate the next instruction range without replaying elimination.
    """
    generalized_load = wp.empty_like(stage.acceleration)
    solved = wp.empty_like(generalized_load)
    device = derivative_values.device
    count = derivative_values.shape[0]
    args = [boundary.residual, boundary.output, is_reverse]
    submit.launch(
        _transfer_kernel,
        count,
        inputs=[*args, False, derivative_values, generalized_load],
        device=device,
    )
    stage.factors.solve_generalized_load(generalized_load, solved)
    submit.launch(
        _transfer_kernel,
        count,
        inputs=[*args, True, derivative_values, solved],
        device=device,
    )
