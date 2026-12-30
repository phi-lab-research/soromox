"""Solve for generalized accelerations using factored effective inertia."""

from collections.abc import Callable

import jax
from jax import Array

from ...arrays import Parameters, State
from ...constraints import InitialConstraintResponse
from ...status import Status


def solve_generalized_loads(
    solve_load: Callable[[Array], Array], generalized_loads: Array
) -> Array:
    """Apply the same inverse effective inertia to each generalized load.

    Args:
        solve_load: Factored solve for one load, optionally batched over worlds.
        generalized_loads: Load rows with shape (..., num_loads, nv).

    Returns:
        Acceleration columns with shape (..., nv, num_loads). Leading world
        axes pass through to the bound solve.
    """
    return jax.vmap(solve_load, in_axes=-2, out_axes=-1)(generalized_loads)


def inertia_response(
    params: Parameters,
    state: State,
    loads: Array,
    *,
    retained: InitialConstraintResponse | None = None,
) -> tuple[Array, Status]:
    """Apply physical inverse inertia at the accepted configuration.

    Args:
        params: Physical parameters.
        state: Current world states.
        loads: Generalized loads in rows of shape (W, num_loads, nv).
        retained: Optional destination for physical inertia before factorization.

    Returns:
        Response columns and per-world solve diagnostics.
    """
    value, status = state.runtime.query("forward_dynamics").evaluate(
        params,
        state,
        generalized_input=loads,
        inertia_only=True,
        retain_inertia=retained is not None,
    )
    if retained is not None:
        value, retained.inertia = value
    return value, status
