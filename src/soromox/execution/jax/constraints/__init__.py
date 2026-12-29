"""Tangent constraint equations and simultaneous mechanical response in JAX."""

from typing import Any

import jax
import jax.numpy as jnp
from jax import Array

from ....model import Closure
from ...arrays import Parameters, State
from ...constraints import ConstraintResult, ConstraintRows, EquationBlock, shifted
from ...status import Status
from ..mechanics.inertia_solve import solve_generalized_loads
from ..status import make_status, merge_status

jax.tree_util.register_dataclass(
    ConstraintRows, data_fields=["values"], meta_fields=["owners"]
)


def _log_rotation(rotation: Array) -> Array:
    """Compute the principal rotation vector, flagging the cut at pi.

    Args:
        rotation: Relative rotation matrix.

    Returns:
        Rotation vector in first frame axes.
    """
    skew = rotation - rotation.T
    vector = jnp.stack([skew[2, 1], skew[0, 2], skew[1, 0]]) / 2
    squared = vector @ vector
    cosine = (jnp.trace(rotation) - 1) / 2
    sine = jnp.sqrt(jnp.where(squared > 1e-12, squared, 1.0))
    factor = jnp.where(
        squared > 1e-12, jnp.arctan2(sine, cosine) / sine, 1 + squared / 6
    )
    return vector * jnp.where((cosine < 0) & (squared <= 1e-12), jnp.nan, factor)


def _geometry(params: Parameters, state: State, owners: tuple) -> tuple[Array, Array]:
    """Stack position residuals and velocity columns.

    Args:
        params: Physical fields.
        state: Trial state.
        owners: Ordered declarations.

    Returns:
        Position errors and tangent Jacobians in world order.
    """
    run = state.runtime
    model = next(iter(run.groups))
    gaps = []
    rows = []
    for entry in owners:
        if isinstance(entry, Closure):
            first, second = (
                run.forward_kinematics(params, state, f, errors="return")[0]
                for f in (entry.first, entry.second)
            )
            left, right = (
                run.jacobian(params, state, f, errors="return")[0]
                for f in (entry.first, entry.second)
            )
            gaps.append(second[:, :3, 3] - first[:, :3, 3])
            rows.append(right[:, 3:] - left[:, 3:])
            if entry.kind == "weld":
                axes = first[:, :3, :3].swapaxes(1, 2)
                relative = axes @ second[:, :3, :3]
                omega = axes @ (right[:, :3] - left[:, :3])
                gaps.append(jax.vmap(_log_rotation)(relative))
                rows.append(
                    jax.vmap(jax.jacfwd(_log_rotation))(relative).reshape((-1, 3, 9))
                    @ jnp.cross(
                        omega.swapaxes(1, 2)[:, :, None, :],
                        relative.swapaxes(1, 2)[:, None, :, :],
                    )
                    .swapaxes(-1, -2)
                    .reshape((run.num_worlds, omega.shape[2], 9))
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
        return _geometry(params, shifted(state, q, state.v), owners)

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
    jac: Array, response: Array, residual: Array, regularization: float
) -> tuple[Array, Array, Array, Status]:
    """Equilibrate and solve in constraint space.

    Args:
        jac: Tangent Jacobian.
        response: Mechanical response to transposed rows.
        residual: Uncorrected error.
        regularization: Diagonal compliance.

    Returns:
        Correction, multipliers, numerical rank and original row diagnostics.
    """
    matrix = jac @ response
    scale = jnp.diagonal(matrix, axis1=1, axis2=2)
    scale = jax.lax.rsqrt(jnp.where(scale > 0, scale, 1))
    scaled = scale[:, :, None] * matrix * scale[:, None, :]
    tol = 32 * jnp.finfo(matrix.dtype).eps * matrix.shape[1]
    rank = jnp.sum(jnp.linalg.eigvalsh(scaled) > tol, axis=1)
    system = (
        scaled
        + regularization
        * jnp.eye(jac.shape[1], dtype=jac.dtype)
        * scale[:, None, :] ** 2
    )
    multipliers = -scale * _product(
        jnp.linalg.pinv(system, rtol=tol, hermitian=True), scale * residual
    )
    correction = _product(response, multipliers)
    error = residual + _product(jac, correction) + regularization * multipliers
    ok = jnp.all(jnp.abs(error) <= 100 * tol * (1 + jnp.abs(residual)), axis=1)
    return correction, multipliers, rank, make_status(jnp.where(ok, 0, 3), 506)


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
    run = state.runtime
    query = run.query("forward_dynamics")
    block = equations(params, state, owners)
    jac = block.jacobian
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
    params: Parameters, state: State, owners: tuple, iterations: int
) -> tuple[State, Status]:
    """Use tangent Newton corrections and a final velocity projection.

    Args:
        params: Physical fields.
        state: Initial guess.
        owners: Ordered declarations.
        iterations: Position iteration count.

    Returns:
        Projected state and consistency check.
    """
    run = state.runtime

    def correct(_: int, q: Array) -> Array:
        """Take a tangent Newton step.

        Args:
            _: Iteration number.
            q: Trial configuration.

        Returns:
            Retracted configuration.
        """
        gap, jac = _geometry(params, shifted(state, q, state.v), owners)
        delta = _solve(jac, jac.swapaxes(1, 2), gap, 0.0)[0]
        return run.retract_configuration(q, delta)

    q = jax.lax.fori_loop(0, iterations, correct, state.q)
    gap, jac = _geometry(params, shifted(state, q, state.v), owners)
    dv, _, _, check = _solve(jac, jac.swapaxes(1, 2), _product(jac, state.v), 0.0)
    ok = jnp.all(jnp.abs(gap) < 256 * jnp.finfo(gap.dtype).eps, axis=1)
    return shifted(state, q, state.v + dv), merge_status(
        check, make_status(jnp.where(ok, 0, 3), 506)
    )
