"""Constrained forward dynamics and reaction forces."""

from contextvars import ContextVar
from typing import Any

import jax
import jax.numpy as jnp

from ...arrays import Parameters, State
from ...constraints import (
    ConstraintResult,
    ConstraintRows,
    is_unilateral,
    width,
)
from ...status import OPERATION_IDS, Status
from ..status import make_status, merge_status
from .active_set import _enforce
from .equations import _product, evaluate_equations
from .solver import _response

recording_derivatives = ContextVar("recording_derivatives", default=False)


@jax.default_matmul_precision("highest")
def forward_dynamics(
    params: Parameters,
    state: State,
    owners: tuple,
    regularization: float,
    **options: Any,
) -> tuple[ConstraintResult, Status]:
    """Solve the free and constraint loads with the same inertia factors.

    Args:
        params: Physical fields.
        state: Current state.
        owners: Ordered declarations.
        regularization: Diagonal compliance.
        **options: Mechanical solve options.

    Returns:
        Constrained dynamics and per-world diagnostics.
    """
    block = evaluate_equations(params, state, owners)
    jacobian = block.jacobian
    initial_response = options.pop("initial_response", None)
    if initial_response is not None and initial_response.inertia is not None:
        options["physical_inertia"] = initial_response.inertia
    retain_physical = (
        initial_response is not None and options.get("implicit_integrator") is None
    )
    # Event localization can need rows that are inactive at the start.
    gaps = (
        block.position_error
        if not retain_physical and is_unilateral(owners[0])
        else None
    )
    free, response, status = _response(
        params, state, jacobian, unilateral_gaps=gaps, **options
    )
    if initial_response is not None and initial_response.inertia is None:
        initial_response.equations = block
        initial_response.response = response if retain_physical else None
    residual = block.acceleration_bias + _product(jacobian, free)
    delta, reaction, rank, check, dependent = _enforce(
        owners,
        block.position_error,
        jacobian,
        response,
        residual,
        regularization,
        velocity=block.velocity_error,
    )
    if recording_derivatives.get() and is_unilateral(owners[-1]):
        tol = 256 * jnp.finfo(jacobian.dtype).eps
        unilateral = jnp.asarray(
            [is_unilateral(x) for x in owners for _ in range(width(x))]
        )
        ambiguous = (
            unilateral
            & (block.position_error <= tol)
            & (block.velocity_error <= tol)
            & (reaction <= tol)
            & (residual + _product(jacobian, delta) <= tol)
        )
        check = merge_status(
            check,
            make_status(
                jnp.where(jnp.any(ambiguous, axis=1), 5, 0),
                OPERATION_IDS["constraint_dynamics"],
            ),
        )
    result = ConstraintResult(
        free + delta,
        ConstraintRows(owners, reaction),
        _product(jacobian.swapaxes(1, 2), reaction),
        rank,
        dependent,
    )
    return result, merge_status(status, check)
