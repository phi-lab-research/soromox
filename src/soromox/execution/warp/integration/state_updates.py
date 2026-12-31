# ruff: noqa: UP018
"""Field operations shared by Warp numerical methods."""

from typing import Any

import warp as wp

from ...arrays import State
from ..scheduling import commands as submit


@wp.kernel
def _add_rate_kernel(
    initial: wp.array2d[Any],
    scale: wp.float64,
    derivative: wp.array2d[Any],
    clock: bool,
    out: wp.array2d[Any],
) -> None:
    """Add a weighted rate to one state field.

    Args:
        initial: Original or partially accumulated field.
        scale: Time increment multiplied by the stage weight.
        derivative: Rate in group row order.
        clock: Use the unit time derivative.
        out: Private trial buffer, possibly the same as initial.

    Returns:
        None. Update one entry per thread.
    """
    world, column = wp.tid()
    rate = wp.float64(1.0)
    if not clock:
        rate = wp.float64(derivative[world, column])
    value = initial[world, column]
    out[world, column] = value + type(value)(scale * rate)


def destination(state: State, out: State | None) -> State:
    """Reserve one private candidate with matching group shapes.

    Args:
        state: Original state.
        out: Optional prepared storage.

    Returns:
        Storage to fill before the candidate is committed.
    """
    if out is not None:
        return out
    return State(state.runtime, {k: wp.empty_like(x) for k, x in state._leaves.items()})


def add_rate(
    initial: wp.array,
    rate: wp.array,
    scale: float,
    out: wp.array,
    *,
    clock: bool = False,
) -> None:
    """Accumulate one field increment or advance the clock.

    Args:
        initial: Accepted field or partial sum.
        rate: Rate array in model row order.
        scale: Time increment including its weight.
        out: Private trial field.
        clock: Use a unit rate.

    Returns:
        None. Write the trial field on the current stream.
    """
    if initial.size:
        submit.launch(
            _add_rate_kernel,
            initial.shape,
            inputs=[initial, wp.float64(scale), rate, clock, out],
            device=initial.device,
        )
