"""Constraint response assembly and simultaneous equality solves."""

from typing import Any

import jax
import jax.numpy as jnp
from jax import Array

from ...arrays import Parameters, State
from ...status import OPERATION_IDS, Status
from ..math.linear_algebra import (
    equilibrate_symmetric,
    least_squares_with_multipliers,
    positive_semidefinite_rank,
)
from ..status import make_status
from .equations import _product


def _solve(
    jacobian: Array,
    response: Array,
    residual: Array,
    regularization: float,
    *,
    position: bool = False,
) -> tuple[Array, Array, Array, Status]:
    """Equilibrate and solve in constraint space.

    Args:
        jacobian: Tangent Jacobian.
        response: Mechanical response to transposed rows.
        residual: Uncorrected error.
        regularization: Diagonal compliance.
        position: Minimize the original gap when tangent rows are dependent.

    Returns:
        Correction, multipliers, numerical rank and original row diagnostics.
    """
    matrix = jacobian @ response
    if jacobian.shape[1] == 1:
        diagonal = matrix[:, 0, 0]
        denominator = diagonal + regularization
        valid = denominator > 0
        multipliers = (
            -residual
            * jnp.where(valid, 1 / jnp.where(valid, denominator, 1), 0)[:, None]
        )
        correction = _product(response, multipliers)
        consistent = (
            (valid | (jnp.abs(residual[:, 0]) <= 256 * jnp.finfo(jacobian.dtype).eps))
            & jnp.isfinite(denominator)
            & jnp.isfinite(residual[:, 0])
        )
        return (
            correction,
            multipliers,
            (diagonal > 0).astype(jnp.int32),
            make_status(
                jnp.where(consistent, 0, 3), OPERATION_IDS["constraint_dynamics"]
            ),
        )
    scaled, scale = equilibrate_symmetric(matrix)
    tol = 32 * jnp.finfo(matrix.dtype).eps * matrix.shape[1]
    rank = positive_semidefinite_rank(scaled, tol)
    # In single precision forming the Gram matrix can lose independent
    # millimetre scale rows. In double precision reuse the symmetric solve
    # to avoid a rectangular SVD for every Newton iteration.
    direct_fit = position and jacobian.dtype == jnp.float32
    if direct_fit:
        correction, multipliers = least_squares_with_multipliers(jacobian, -residual)
    elif position:
        multipliers = -_product(
            jnp.linalg.pinv(matrix, rtol=tol, hermitian=True), residual
        )
    elif regularization:
        # Rank describes the physical rows. Equilibrate the regularized
        # system separately so a vanishing physical row cannot dominate it.
        system = matrix + regularization * jnp.eye(
            jacobian.shape[1], dtype=jacobian.dtype
        )
        system, scale = equilibrate_symmetric(system)
        multipliers = (
            -scale * jnp.linalg.solve(system, (scale * residual)[..., None])[..., 0]
        )
    else:
        multipliers = -scale * _product(
            jnp.linalg.pinv(scaled, rtol=tol, hermitian=True), scale * residual
        )
    if not direct_fit:
        correction = _product(response, multipliers)
    error = residual + _product(jacobian, correction) + regularization * multipliers
    ok = jnp.all(jnp.abs(error) <= 100 * tol * (1 + jnp.abs(residual)), axis=1)
    return (
        correction,
        multipliers,
        rank,
        make_status(jnp.where(ok, 0, 3), OPERATION_IDS["constraint_dynamics"]),
    )


def guard_response(state: State, jacobian: Array) -> bool:
    """Choose whether to branch around a potentially inactive solve.

    Args:
        state: Current state and execution device.
        jacobian: Batched constraint rows.

    Returns:
        Whether to test separation before applying the response. The scalar
        GPU solve fuses with its mask and avoids a device control flow boundary.
    """
    return jacobian.shape[1] != 1 or state.runtime.device.platform != "gpu"


def separated(gaps: Array) -> Array:
    """Check whether every unilateral row is outside the activation tolerance.

    Args:
        gaps: Signed distances in physical row units.

    Returns:
        Scalar device predicate for the current instant only.
    """
    return jnp.all(gaps > 256 * jnp.finfo(gaps.dtype).eps)


def _response(
    params: Parameters,
    state: State,
    jacobian: Array,
    *,
    unilateral_gaps: Array | None = None,
    **options: Any,
) -> tuple[Array, Array, Status]:
    """Apply the selected inertia inverse to transposed rows.

    Args:
        params: Physical fields.
        state: State at the evaluation point.
        jacobian: Constraint Jacobian.
        unilateral_gaps: Gaps when only instantaneous bound responses are needed.
        **options: Optional load, implicit method and solve storage.

    Returns:
        Free acceleration, response columns and diagnostics.
    """
    runtime = state.runtime
    query = runtime.query("forward_dynamics")
    force = options.pop("generalized_input", None)
    load = (
        jnp.zeros_like(state.v)
        if force is None
        else jnp.broadcast_to(force, state.v.shape)
    )

    def combined() -> tuple[Array, Array, Status]:
        """Solve free and constraint loads together.

        Returns:
            Free acceleration, response columns and diagnostics.
        """
        loads = jnp.concatenate((load[:, None], jacobian), axis=1)
        values, status = query.evaluate(
            params, state, generalized_input=loads, **options
        )
        return values[:, :, 0], values[:, :, 1:], status

    if unilateral_gaps is None or not guard_response(state, jacobian):
        return combined()

    def free_only() -> tuple[Array, Array, Status]:
        """Skip responses when all bounds are separated.

        Returns:
            Free acceleration, unused zero columns and diagnostics.
        """
        free, status = query.evaluate(params, state, generalized_input=load, **options)
        return free, jnp.zeros_like(jacobian.swapaxes(1, 2)), status

    return jax.lax.cond(separated(unilateral_gaps), free_only, combined)
