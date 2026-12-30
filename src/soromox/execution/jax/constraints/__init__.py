"""Tangent constraint equations and simultaneous mechanical response in JAX."""

from typing import Any

import jax
import jax.numpy as jnp
from jax import Array

from ....model import Closure
from ...arrays import Parameters, State
from ...constraints import ConstraintResult, ConstraintRows, EquationBlock, shifted
from ...status import OPERATION_IDS, Status
from ..math.lie_algebra import so3
from ..math.linear_algebra import least_squares_with_multipliers
from ..mechanics.inertia_solve import solve_generalized_loads
from ..status import make_status, merge_status

jax.tree_util.register_dataclass(
    ConstraintRows, data_fields=["values"], meta_fields=["owners"]
)


def _constraint_kinematics(
    params: Parameters, state: State, owners: tuple
) -> tuple[Array, Array]:
    """Assemble constraint position errors and their tangent Jacobians.

    Args:
        params: Physical fields.
        state: Trial state.
        owners: Ordered declarations.

    Returns:
        Position errors and tangent Jacobians in world order.
    """
    runtime = state.runtime
    model = next(iter(runtime.groups))
    frames = {}
    gaps = []
    rows = []
    for entry in owners:
        if isinstance(entry, Closure):
            for frame in (entry.first, entry.second):
                if frame not in frames:
                    frames[frame] = (
                        runtime.forward_kinematics(
                            params, state, frame, errors="return"
                        )[0],
                        runtime.jacobian(params, state, frame, errors="return")[0],
                    )
            first, left = frames[entry.first]
            second, right = frames[entry.second]
            gaps.append(second[:, :3, 3] - first[:, :3, 3])
            rows.append(right[:, 3:] - left[:, 3:])
            if entry.kind == "weld":
                axes = first[:, :3, :3].swapaxes(1, 2)
                relative = axes @ second[:, :3, :3]
                omega = axes @ (right[:, :3] - left[:, :3])
                gaps.append(jax.vmap(so3.log)(relative))
                rows.append(
                    jax.vmap(jax.jacfwd(so3.log))(relative).reshape((-1, 3, 9))
                    @ jnp.cross(
                        omega.swapaxes(1, 2)[:, :, None, :],
                        relative.swapaxes(1, 2)[:, None, :, :],
                    )
                    .swapaxes(-1, -2)
                    .reshape((runtime.num_worlds, omega.shape[2], 9))
                    .swapaxes(1, 2)
                )
        else:
            column = model[entry.coordinate]
            gaps.append(state.q[:, column.q] - entry.target)
            rows.append(jnp.zeros_like(state.v).at[:, column.v].set(1)[:, None, :])
    if not gaps:
        return state.q[:, :0], state.v[:, None, :][:, :0]
    return jnp.concatenate(gaps, 1), jnp.concatenate(rows, 1)


# Reduced precision in frame products is amplified by the inverse inertia
# of flexible modes. Use the same precision as the mechanical solve.
@jax.default_matmul_precision("highest")
def equations(params: Parameters, state: State, owners: tuple) -> EquationBlock:
    """Differentiate the velocity rows along the current tangent.

    Args:
        params: Physical fields.
        state: Trial state.
        owners: Ordered declarations.

    Returns:
        Position, velocity, Jacobian and convective acceleration.
    """

    def along(q: Array) -> tuple[Array, Array]:
        """Evaluate at a displaced configuration.

        Args:
            q: Configuration rows.

        Returns:
            Positions and tangent rows.
        """
        return _constraint_kinematics(params, shifted(state, q, state.v), owners)

    (gap, jac), (_, rate) = jax.jvp(
        along, (state.q,), (state.runtime.configuration_derivative(state.q, state.v),)
    )
    return EquationBlock(gap, _product(jac, state.v), jac, _product(rate, state.v))


def _product(matrix: Array, vector: Array) -> Array:
    """Multiply each world matrix by its vector.

    Args:
        matrix: Matrix batch.
        vector: Column vectors in world order.

    Returns:
        Row values.
    """
    return jnp.einsum("wij,wj->wi", matrix, vector)


def _solve(
    jac: Array,
    response: Array,
    residual: Array,
    regularization: float,
    *,
    position: bool = False,
) -> tuple[Array, Array, Array, Status]:
    """Equilibrate and solve in constraint space.

    Args:
        jac: Tangent Jacobian.
        response: Mechanical response to transposed rows.
        residual: Uncorrected error.
        regularization: Diagonal compliance.
        position: Minimize the original gap when tangent rows are dependent.

    Returns:
        Correction, multipliers, numerical rank and original row diagnostics.
    """
    matrix = jac @ response
    scale = jnp.diagonal(matrix, axis1=1, axis2=2)
    scale = jax.lax.rsqrt(jnp.where(scale > 0, scale, 1))
    scaled = scale[:, :, None] * matrix * scale[:, None, :]
    tol = 32 * jnp.finfo(matrix.dtype).eps * matrix.shape[1]
    rank = jnp.sum(jnp.linalg.eigvalsh(scaled) > tol, axis=1)
    # In single precision forming the Gram matrix can lose independent
    # millimetre scale rows. In double precision reuse the symmetric solve
    # to avoid a rectangular SVD for every Newton iteration.
    direct_fit = position and jac.dtype == jnp.float32
    if direct_fit:
        correction, multipliers = least_squares_with_multipliers(jac, -residual)
    elif position:
        multipliers = -_product(
            jnp.linalg.pinv(matrix, rtol=tol, hermitian=True), residual
        )
    elif regularization:
        # Rank describes the physical rows. Equilibrate the regularized
        # system separately so a vanishing physical row cannot dominate it.
        system = matrix + regularization * jnp.eye(jac.shape[1], dtype=jac.dtype)
        scale = jax.lax.rsqrt(jnp.diagonal(system, axis1=1, axis2=2))
        system = scale[:, :, None] * system * scale[:, None, :]
        multipliers = (
            -scale * jnp.linalg.solve(system, (scale * residual)[..., None])[..., 0]
        )
    else:
        multipliers = -scale * _product(
            jnp.linalg.pinv(scaled, rtol=tol, hermitian=True), scale * residual
        )
    if not direct_fit:
        correction = _product(response, multipliers)
    error = residual + _product(jac, correction) + regularization * multipliers
    ok = jnp.all(jnp.abs(error) <= 100 * tol * (1 + jnp.abs(residual)), axis=1)
    return (
        correction,
        multipliers,
        rank,
        make_status(jnp.where(ok, 0, 3), OPERATION_IDS["constraint_dynamics"]),
    )


@jax.default_matmul_precision("highest")
def _response(
    params: Parameters, state: State, jac: Array, **options: Any
) -> tuple[Array, Array, Status]:
    """Apply the selected inertia inverse to transposed rows.

    Args:
        params: Physical fields.
        state: State at the evaluation point.
        jac: Constraint Jacobian.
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
    free, solve, status = jax.linearize(
        lambda x: query.evaluate(params, state, generalized_input=x, **options),
        load,
        has_aux=True,
    )
    response = solve_generalized_loads(solve, jac)
    return free, response, status


@jax.default_matmul_precision("highest")
def dynamics(
    params: Parameters,
    state: State,
    owners: tuple,
    regularization: float,
    **options: Any,
) -> tuple[ConstraintResult, Status]:
    """Reuse the load derivative of the selected free dynamics solve.

    Args:
        params: Physical fields.
        state: Current state.
        owners: Ordered declarations.
        regularization: Diagonal compliance.
        **options: Mechanical solve options.

    Returns:
        Constrained dynamics and per-world diagnostics.
    """
    block = equations(params, state, owners)
    jac = block.jacobian
    free, response, status = _response(params, state, jac, **options)
    residual = block.acceleration_bias + _product(jac, free)
    delta, reaction, rank, check = _solve(jac, response, residual, regularization)
    result = ConstraintResult(
        free + delta,
        ConstraintRows(owners, reaction),
        _product(jac.swapaxes(1, 2), reaction),
        rank,
        jac.shape[1] - rank,
    )
    return result, merge_status(status, check)


@jax.default_matmul_precision("highest")
def project(
    params: Parameters,
    state: State,
    owners: tuple,
    max_iterations: int,
    tolerance: float,
) -> tuple[State, Status]:
    """Use tangent Newton corrections and a final velocity projection.

    Args:
        params: Physical fields.
        state: Initial guess.
        owners: Ordered declarations.
        max_iterations: Maximum position corrections per world.
        tolerance: Absolute position tolerance in each row's units.

    Returns:
        Projected state and consistency check.
    """
    runtime = state.runtime

    def converged(gap: Array) -> Array:
        """Check every physical row.

        Args:
            gap: Signed position residuals.

        Returns:
            One completion flag per world.
        """
        return jnp.all(jnp.abs(gap) <= tolerance, axis=1)

    def correct(carry: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
        """Take one tangent Newton step.

        Args:
            carry: Configuration, position errors and Jacobian.

        Returns:
            Updated configuration and its linearization.
        """
        q, gap, jac = carry
        delta = _solve(jac, jac.swapaxes(1, 2), gap, 0.0, position=True)[0]
        # A consistent guess still has a nontrivial projection derivative.
        # Preserve the first tangent correction without moving closed worlds.
        delta = jnp.where(
            converged(gap)[:, None], delta - jax.lax.stop_gradient(delta), delta
        )
        q = runtime.retract_configuration(q, delta)
        return q, *_constraint_kinematics(params, shifted(state, q, state.v), owners)

    def advance(
        index: int, carry: tuple[Array, Array, Array]
    ) -> tuple[Array, Array, Array]:
        """Skip further solves once all worlds have converged.

        Args:
            index: Zero-based correction index.
            carry: Current coordinates and constraint rows.

        Returns:
            Next iterate or the last converged iterate.
        """
        needed = (index == 0) | ~jnp.all(converged(carry[1]))
        return jax.lax.cond(needed, correct, lambda current: current, carry)

    initial = (state.q, *_constraint_kinematics(params, state, owners))
    # A static upper bound keeps the scan transposable for reverse products.
    q, gap, jac = (
        correct(initial)
        if max_iterations == 1
        else jax.lax.fori_loop(0, max_iterations, advance, initial)
    )
    response = jac.swapaxes(1, 2)
    if state.v.shape[1] > 1:
        _, response, inertia_status = _response(params, shifted(state, q, state.v), jac)
    dv, _, _, check = _solve(jac, response, _product(jac, state.v), 0.0)
    if state.v.shape[1] > 1:
        check = merge_status(inertia_status, check)
    ok = converged(gap)
    return shifted(state, q, state.v + dv), merge_status(
        check, make_status(jnp.where(ok, 0, 3), OPERATION_IDS["constraint_dynamics"])
    )
