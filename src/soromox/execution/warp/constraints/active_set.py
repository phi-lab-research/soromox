# ruff: noqa: UP018
"""Binding inequalities and smooth reaction derivatives."""

from typing import Any

import warp as wp


@wp.func
def _select_pivot(
    w: int,
    jacobian: wp.array3d[wp.float64],
    response: wp.array3d[wp.float64],
    free: wp.array2d[Any],
    error: wp.array2d[wp.float64],
    position: wp.array2d[wp.float64],
    speed: wp.array2d[wp.float64],
    bilateral: int,
    active: wp.array2d[int],
    mode: int,
    tolerance: wp.float64,
    position_tolerance: wp.float64,
    reaction: wp.array2d[wp.float64],
) -> int:
    """Select the most violated eligible inequality in one world.

    Args:
        w: World index.
        jacobian: Physical tangent rows.
        response: Transposed response columns.
        free: Uncorrected motion.
        error: Residual offsets.
        position: Signed gaps.
        speed: Relative speeds.
        bilateral: Number of permanent rows.
        active: Current row selection.
        mode: Acceleration, position, velocity or impulse solve.
        tolerance: Complementarity tolerance.
        position_tolerance: Requested position tolerance.
        reaction: Active row multipliers.

    Returns:
        Row to toggle, or minus one if all eligible conditions are satisfied.
    """
    count = jacobian.shape[1]
    n = jacobian.shape[2]
    pivot = int(-1)
    largest = wp.min(position_tolerance, tolerance) if mode == 1 else tolerance
    for i in range(bilateral, count):
        eligible = mode == 1 or (
            position[w, i] <= tolerance and (mode != 0 or speed[w, i] <= tolerance)
        )
        if eligible:
            violation = -reaction[w, i]
            if active[w, i] == 0:
                violation = wp.float64(0.0) if mode == 2 else -error[w, i]
                for k in range(n):
                    component = wp.float64(0.0)
                    if mode != 1:
                        component += wp.float64(free[w, k])
                    for j in range(count):
                        component += response[w, j, k] * reaction[w, j]
                    violation -= jacobian[w, i, k] * component
            if violation > largest:
                largest = violation
                pivot = i
    return pivot


@wp.kernel(enable_backward=False)
def freeze_constraint_reactions_kernel(
    gap: wp.array2d[wp.float64],
    speed: wp.array2d[wp.float64],
    bias: wp.array2d[wp.float64],
    acceleration: wp.array2d[Any],
    reaction: wp.array2d[wp.float64],
    bilateral: int,
    tolerance: wp.float64,
    jacobian: wp.array3d[wp.float64],
    response: wp.array3d[wp.float64],
    codes: wp.array[int],
) -> None:
    """Remove released rows and report ambiguous force derivatives.

    Args:
        gap: Signed distances.
        speed: Relative normal velocities.
        bias: Convective accelerations.
        acceleration: Constrained accelerations.
        reaction: Primal multipliers.
        bilateral: Number of permanent rows.
        tolerance: Active set tolerance.
        jacobian: Private tangent matrix.
        response: Private inverse inertia responses.
        codes: Derivative diagnostics.

    Returns:
        None. Zero released rows in both retained arrays.
    """
    w = wp.tid()
    codes[w] = 0
    for i in range(bilateral, gap.shape[1]):
        if reaction[w, i] <= tolerance:
            if gap[w, i] <= tolerance and speed[w, i] <= tolerance:
                slack = bias[w, i]
                for j in range(jacobian.shape[2]):
                    slack += jacobian[w, i, j] * wp.float64(acceleration[w, j])
                if slack <= tolerance:
                    codes[w] = 5
            for j in range(jacobian.shape[2]):
                jacobian[w, i, j] = wp.float64(0.0)
                response[w, i, j] = wp.float64(0.0)
