"""Select binding inequalities and validate complementary reactions."""

import jax
import jax.numpy as jnp
from jax import Array

from ...constraints import (
    is_unilateral,
    width,
)
from ...status import OPERATION_IDS, Status
from ..status import make_status, merge_status
from .equations import _product
from .solver import _solve


def _enforce(
    owners: tuple,
    gap: Array,
    jacobian: Array,
    response: Array,
    residual: Array,
    regularization: float,
    *,
    velocity: Array | None = None,
    position: bool = False,
    position_tolerance: float | None = None,
) -> tuple[Array, Array, Array, Status, Array]:
    """Add violated bounds and release tensile normal reactions.

    Args:
        owners: Ordered declarations.
        gap: Signed gaps, positive in free space.
        jacobian: Tangent rows.
        response: Columns of the inverse mechanical response.
        residual: Free error at the requested derivative level.
        regularization: Diagonal compliance.
        velocity: Relative speeds when checking acceleration eligibility.
        position: Include all inequalities during position projection.
        position_tolerance: Absolute tolerance for position violations.

    Returns:
        Correction, multipliers, physical rank, diagnostics and dependent row count.
    """
    if not is_unilateral(owners[-1]):
        solved = _solve(jacobian, response, residual, regularization, position=position)
        return (*solved, jacobian.shape[1] - solved[2])
    unilateral = jnp.asarray(
        [is_unilateral(x) for x in owners for _ in range(width(x))]
    )
    tolerance = 256 * jnp.finfo(gap.dtype).eps
    if position_tolerance is not None:
        tolerance = jnp.minimum(tolerance, position_tolerance)
    eligible = unilateral & (position | (gap <= tolerance))
    if velocity is not None:
        eligible &= velocity <= tolerance

    def solve(active: Array) -> tuple:
        """Solve with released rows set to zero.

        Args:
            active: Active row flags.

        Returns:
            Masked response solution.
        """
        return _solve(
            jacobian * active[:, :, None],
            response * active[:, None, :],
            residual * active,
            regularization,
            position=position,
        )

    def update(carry: tuple) -> tuple:
        """Pivot one violated condition per world.

        Args:
            carry: Pivot count, active rows and whether a pivot is needed.

        Returns:
            Updated count, selection and continuation flag.
        """
        index, active, _ = carry
        delta, force, _, _ = solve(active)
        error = residual + _product(jacobian, delta)
        violation = jnp.where(active, -force, -error)
        violation = jnp.where(eligible, violation, -jnp.inf)
        pivot = jnp.argmax(violation, axis=1)
        toggle = (jnp.arange(jacobian.shape[1]) == pivot[:, None]) & (
            violation > tolerance
        )
        return index + 1, active ^ toggle, jnp.any(toggle)

    if gap.shape[1] == 1:
        active = eligible & (residual < 0)
        solved = solve(active)
        return (*solved, active[:, 0].astype(jnp.int32) - solved[2])
    initial = jnp.broadcast_to(~unilateral, gap.shape)
    # Only the discrete selection depends on this loop. Differentiate
    # the final linear solve on the selected rows, never the pivot history.
    num_bounds = sum(width(owner) for owner in owners if is_unilateral(owner))
    needs_solve = jnp.any(initial) | jnp.any(eligible & (residual < -tolerance))
    _, active, _ = jax.lax.while_loop(
        lambda carry: (carry[0] < 2 * num_bounds + 1) & carry[2],
        update,
        (0, initial, needs_solve),
    )

    def inactive() -> tuple:
        """Skip factorization when every unilateral constraint is inactive.

        Returns:
            Zero correction, multipliers and rank with successful status.
        """
        rank = jnp.zeros_like(jnp.sum(active, axis=1))
        return (
            jnp.zeros(response.shape[:2], response.dtype),
            jnp.zeros_like(residual),
            rank,
            make_status(rank, OPERATION_IDS["constraint_dynamics"]),
        )

    delta, force, rank, status = jax.lax.cond(
        needs_solve, lambda: solve(active), inactive
    )
    slack = residual + _product(jacobian, delta) + regularization * force
    invalid = jnp.any(
        eligible
        & ((force < -tolerance) | (slack < -tolerance * (1 + jnp.abs(residual)))),
        axis=1,
    )
    return (
        delta,
        force,
        rank,
        merge_status(
            status,
            make_status(jnp.where(invalid, 3, 0), OPERATION_IDS["constraint_dynamics"]),
        ),
        jnp.sum(active, axis=1) - rank,
    )
