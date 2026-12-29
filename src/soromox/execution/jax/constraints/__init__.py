"""Tangent constraint equations and simultaneous mechanical response in JAX."""

from contextvars import ContextVar
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array

from ....model import Closure, TransmissionCoordinateConstraint
from ...arrays import Parameters, State
from ...constraints import (
    ConstraintResult,
    ConstraintRows,
    EquationBlock,
    is_unilateral,
    shifted,
    width,
)
from ...status import OPERATION_IDS, Status
from ..math.lie_algebra import so3
from ..math.linear_algebra import least_squares_with_multipliers
from ..mechanics.inertia_solve import solve_generalized_loads
from ..status import make_status, merge_status
from .activation import differentiate_activations

recording_derivatives = ContextVar("recording_derivatives", default=False)

jax.tree_util.register_dataclass(
    ConstraintRows, data_fields=["values"], meta_fields=["owners", "operations"]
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
    transmissions = None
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
            sign = -1 if entry.relation == "upper" else 1
            if isinstance(entry, TransmissionCoordinateConstraint):
                if transmissions is None:
                    transmissions = runtime.query("actuation_matrix").evaluate(
                        params, state, None, None, compute_efforts=False
                    )[0][model]
                index = model[entry.actuator].effort.start + entry.channel
                gaps.append(
                    sign
                    * (
                        transmissions.transmission_coordinates[:, index : index + 1]
                        - entry.target
                    )
                )
                rows.append(
                    sign
                    * transmissions.actuation_matrix[:, :, index, None].swapaxes(1, 2)
                )
            else:
                column = model[entry.coordinate]
                gaps.append(sign * (state.q[:, column.q] - entry.target))
                rows.append(
                    jnp.zeros_like(state.v).at[:, column.v].set(sign)[:, None, :]
                )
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

    (gap, jacobian), (_, rate) = jax.jvp(
        along, (state.q,), (state.runtime.configuration_derivative(state.q, state.v),)
    )
    return EquationBlock(
        gap, _product(jacobian, state.v), jacobian, _product(rate, state.v)
    )


def product(jacobian: Array, vector: Array, transpose: bool) -> Array:
    """Apply a packed tangent map or its transpose.

    Args:
        jacobian: Constraint rows.
        vector: Generalized velocities or row multipliers.
        transpose: Map row multipliers to forces.

    Returns:
        One result per world.
    """
    matrix = jacobian.swapaxes(1, 2) if transpose else jacobian
    if (
        vector.ndim != 2
        or vector.shape[0] not in (1, matrix.shape[0])
        or vector.shape[1] != matrix.shape[2]
    ):
        raise ValueError("Incompatible constraint product")
    return _product(matrix, vector)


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
    scale = jnp.diagonal(matrix, axis1=1, axis2=2)
    scale = jax.lax.rsqrt(jnp.where(scale > 0, scale, 1))
    scaled = scale[:, :, None] * matrix * scale[:, None, :]
    tol = 32 * jnp.finfo(matrix.dtype).eps * matrix.shape[1]
    rank = jnp.sum(jnp.linalg.eigvalsh(scaled) > tol, axis=1)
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
    error = residual + _product(jacobian, correction) + regularization * multipliers
    ok = jnp.all(jnp.abs(error) <= 100 * tol * (1 + jnp.abs(residual)), axis=1)
    return (
        correction,
        multipliers,
        rank,
        make_status(jnp.where(ok, 0, 3), OPERATION_IDS["constraint_dynamics"]),
    )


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

    def update(_: int, active: Array) -> Array:
        """Pivot one violated condition per world.

        Args:
            _: Pivot number.
            active: Previous row selection.

        Returns:
            Next selection.
        """
        delta, force, _, _ = solve(active)
        error = residual + _product(jacobian, delta)
        violation = jnp.where(active, -force, -error)
        violation = jnp.where(eligible, violation, -jnp.inf)
        index = jnp.argmax(violation, axis=1)
        return active ^ (
            (jnp.arange(jacobian.shape[1]) == index[:, None]) & (violation > tolerance)
        )

    if gap.shape[1] == 1:
        active = eligible & (residual < 0)
        solved = solve(active)
        return (*solved, active[:, 0].astype(jnp.int32) - solved[2])
    initial = jnp.broadcast_to(~unilateral, gap.shape)
    active = jax.lax.fori_loop(0, 2 * gap.shape[1] + 1, update, initial)
    delta, force, rank, status = solve(active)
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


def _response(
    params: Parameters, state: State, jacobian: Array, **options: Any
) -> tuple[Array, Array, Status]:
    """Apply the selected inertia inverse to transposed rows.

    Args:
        params: Physical fields.
        state: State at the evaluation point.
        jacobian: Constraint Jacobian.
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
    response = solve_generalized_loads(solve, jacobian)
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
    jacobian = block.jacobian
    free, response, status = _response(params, state, jacobian, **options)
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

    unilateral = jnp.asarray(
        [is_unilateral(x) for x in owners for _ in range(width(x))]
    )

    def converged(gap: Array) -> Array:
        """Check every physical row.

        Args:
            gap: Signed position residuals.

        Returns:
            One completion flag per world.
        """
        gap = jnp.where(unilateral, jnp.minimum(gap, 0), gap)
        return jnp.all(jnp.abs(gap) <= tolerance, axis=1)

    def iterate(
        params: Parameters, state: State, *, differentiating: bool = False
    ) -> tuple[Array, Array, Array]:
        """Reuse the final constraint linearization in the velocity solve.

        Args:
            params: Physical inputs to the frame and transmission queries.
            state: Initial guess.
            differentiating: Use a statically bounded, transposable scan.

        Returns:
            Corrected coordinates, gaps and tangent rows.
        """

        def correct(carry: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
            """Take one tangent Newton step.

            Args:
                carry: Configuration, position errors and Jacobian.

            Returns:
                Updated configuration and its linearization.
            """
            q, gap, jacobian = carry
            delta = _enforce(
                owners,
                gap,
                jacobian,
                jacobian.swapaxes(1, 2),
                gap,
                0.0,
                position=True,
                position_tolerance=tolerance,
            )[0]
            # A consistent guess still has a nontrivial projection derivative.
            # Preserve the first tangent correction without moving closed worlds.
            delta = jnp.where(
                converged(gap)[:, None], delta - jax.lax.stop_gradient(delta), delta
            )
            q = runtime.retract_configuration(q, delta)
            return q, *_constraint_kinematics(
                params, shifted(state, q, state.v), owners
            )

        initial = (state.q, *_constraint_kinematics(params, state, owners))
        if max_iterations == 1:
            return correct(initial)
        if not differentiating:
            # End the device loop rather than launching a branch for every
            # unused correction. The velocity projection still runs below.
            _, result = jax.lax.while_loop(
                lambda carry: (
                    (carry[0] < max_iterations) & ~jnp.all(converged(carry[1][1]))
                ),
                lambda carry: (carry[0] + 1, correct(carry[1])),
                (0, initial),
            )
            return result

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

        return jax.lax.fori_loop(0, max_iterations, advance, initial)

    # A data-dependent while loop has no reverse rule. Keep the same Newton
    # corrections in a bounded scan only when forming derivative products.
    position = jax.custom_jvp(iterate)

    @position.defjvp
    def position_jvp(primals: tuple, tangents: tuple) -> tuple:
        """Linearize the bounded position solve, including at exact closure.

        Args:
            primals: Physical parameters and the initial state.
            tangents: Perturbations in the corresponding leaves.

        Returns:
            Position outputs and their directional derivatives.
        """
        return jax.jvp(
            lambda p, x: iterate(p, x, differentiating=True), primals, tangents
        )

    q, gap, jacobian = (
        position(params, state) if max_iterations > 1 else iterate(params, state)
    )
    response = jacobian.swapaxes(1, 2)
    if state.v.shape[1] > 1:
        _, response, inertia_status = _response(
            params, shifted(state, q, state.v), jacobian
        )
    dv, _, _, check, _ = _enforce(
        owners, gap, jacobian, response, _product(jacobian, state.v), 0.0
    )
    if state.v.shape[1] > 1:
        check = merge_status(inertia_status, check)
    ok = converged(gap)
    return shifted(state, q, state.v + dv), merge_status(
        check, make_status(jnp.where(ok, 0, 3), OPERATION_IDS["constraint_dynamics"])
    )


def project_coordinate_limits(
    trial_state: State,
    initial_state: State | None,
    lower_coordinate_limit: float,
    upper_coordinate_limit: float,
) -> tuple[State, Status]:
    """Enforce the lower and upper bounds of a single coordinate.

    Args:
        trial_state: Trial state, including filter state.
        initial_state: Accepted start for an endpoint, otherwise None.
        lower_coordinate_limit: Lower stop, possibly negative infinity.
        upper_coordinate_limit: Upper stop, possibly positive infinity.

    Returns:
        Admissible state and feasibility diagnostics.
    """
    q, v = trial_state.q, trial_state.v
    ambiguous = jnp.zeros_like(q, dtype=bool)
    if initial_state is not None and lower_coordinate_limit < upper_coordinate_limit:
        # Interpolate normal velocity and solve the resulting quadratic gap.
        # After reaching a bound, allow acceleration away from it.
        dt = trial_state.time - initial_state.time
        speed = jnp.abs(initial_state.v)
        sign = jnp.sign(initial_state.v)
        gap = jnp.where(
            sign > 0,
            upper_coordinate_limit - initial_state.q,
            initial_state.q - lower_coordinate_limit,
        )
        acceleration = sign * (initial_state.v - v) / jnp.where(dt > 0, dt, 1.0)
        finite = jnp.isfinite(gap)
        gap = jnp.where(finite, gap, 0.0)
        discriminant = speed**2 - 2 * acceleration * gap
        root = jnp.sqrt(jnp.where(discriminant > 0, discriminant, 1.0))
        activation_time = 2 * gap / (speed + root)
        hit = finite & (speed > 0) & (discriminant > 0) & (activation_time <= dt)
        if recording_derivatives.get():
            tolerance = 256 * jnp.finfo(q.dtype).eps
            grazing = (
                finite
                & (speed > 0)
                & (speed <= acceleration * dt)
                & (jnp.abs(discriminant) <= tolerance * speed**2)
            )
            ambiguous = grazing | (hit & (dt - activation_time <= tolerance * dt))
        rebound = jnp.maximum(acceleration, 0) * (dt - activation_time)
        q = jnp.where(
            hit,
            initial_state.q + sign * (gap - 0.5 * rebound * (dt - activation_time)),
            q,
        )
        v = jnp.where(hit, -sign * rebound, v)
    v = jnp.where(
        ((q <= lower_coordinate_limit) & (v < 0))
        | ((q >= upper_coordinate_limit) & (v > 0)),
        0.0,
        v,
    )
    valid = (
        jnp.isfinite(trial_state.q)
        & jnp.isfinite(trial_state.v)
        & (lower_coordinate_limit <= upper_coordinate_limit)
    )
    return shifted(
        trial_state, jnp.clip(q, lower_coordinate_limit, upper_coordinate_limit), v
    ), make_status(
        jnp.where(valid[:, 0], jnp.where(ambiguous[:, 0], 5, 0), 3),
        OPERATION_IDS["constraint_dynamics"],
    )


def resolve_constraint_activations(
    params: Parameters, initial_state: State, trial_state: State
) -> tuple[State, Status]:
    """Apply impulses when unilateral constraints become active during a step.

    Resolve constraints that activate together in one solve. Each impulse
    changes the remaining motion and can activate or release other bounds.

    Args:
        params: Mechanical inputs.
        initial_state: Consistent state at the interval start.
        trial_state: Proposed endpoint before projection.

    Returns:
        Endpoint corrected for the impulses and remaining motion, and diagnostics.
    """
    runtime = initial_state.runtime
    owners = runtime.constraint_owners[runtime.models[0]]
    gap, jacobian = _constraint_kinematics(params, initial_state, owners)
    _, end_jacobian = _constraint_kinematics(params, trial_state, owners)
    start = _product(jacobian, initial_state.v)
    end = _product(end_jacobian, trial_state.v)
    dt = trial_state.time - initial_state.time
    change = (end - start) / jnp.where(dt > 0, dt, 1)
    tolerance = 256 * jnp.finfo(gap.dtype).eps
    _, response, status = _response(params, initial_state, jacobian)
    diagnose = recording_derivatives.get()

    unilateral = jnp.asarray(
        [is_unilateral(x) for x in owners for _ in range(width(x))]
    )

    def accumulate_impulses(
        gap: Array, start: Array, change: Array, matrix: Array, dt: Array
    ) -> tuple:
        """Accumulate impulses and their displacement contributions in row order.

        Args:
            gap: Initial signed distances.
            start: Initial relative speeds.
            change: Interpolated relative accelerations.
            matrix: Change in row speeds per unit impulse.
            dt: Step duration per world.

        Returns:
            Time weighted impulses, total impulses, activation flags and diagnostics.
        """

        def next_activation(carry: tuple) -> tuple:
            """Find the next unilateral constraint activation in each world.

            Args:
                carry: Current relative motion and accumulated impulses.

            Returns:
                Time increment, hit mask, crossing rows and grazing flags.
            """
            remaining, distance, rate = carry[:3]
            change = carry[-1]
            distance = jnp.maximum(distance, 0)
            disc = rate**2 - 2 * change * distance
            root = jnp.sqrt(jnp.where(disc > 0, disc, 1))
            returning = (rate > 0) & (change < 0)
            activation_time = jnp.where(
                returning,
                -(rate + root) / jnp.where(returning, change, 1),
                2 * distance / jnp.where(root > rate, root - rate, 1),
            )
            crossing = (
                unilateral
                & ((distance > tolerance) | ((rate > tolerance) & returning))
                & (disc > 0)
                & (returning | (root > rate))
                & (activation_time > 0)
                & (activation_time <= remaining)
            )
            first = jnp.min(
                jnp.where(crossing, activation_time, remaining), axis=1, keepdims=True
            )
            hit = jnp.any(crossing, axis=1, keepdims=True)
            grazing = (
                unilateral
                & (rate < 0)
                & (rate + first * change >= 0)
                & (jnp.abs(disc) <= tolerance * rate**2)
            )
            return first, hit, crossing, jnp.any(grazing, axis=1)

        def advance(carry: tuple) -> tuple:
            """Apply simultaneous impulses at the next activation time.

            Args:
                carry: Relative motion, accumulated impulses and diagnostics.

            Returns:
                Updated per-world fields.
            """
            (
                remaining,
                distance,
                rate,
                motion,
                impulses,
                had_activation,
                codes,
                previous,
                acceleration,
            ) = carry
            first, hit, crossing, grazing = next_activation(carry)
            incident = rate + first * acceleration
            updated = distance + first * (rate + incident) * 0.5
            eligible = unilateral & (updated <= tolerance) & hit
            # Solve directly for impulse multipliers in row space. Map back to
            # generalized velocities only once, after the last event.
            identity = jnp.broadcast_to(
                jnp.eye(matrix.shape[1], dtype=matrix.dtype), matrix.shape
            )
            mask = jnp.where(eligible, 0, 1).astype(distance.dtype)
            jump, _, _, check, _ = _enforce(
                owners, mask, matrix, identity, jnp.where(eligible, incident, 0), 0.0
            )
            outgoing = incident + _product(matrix, jump)
            left = remaining - first
            # Recompute sustained reactions from the original interpolant.
            # Replace the old reaction over the remaining interval so a later
            # impulse can also release a previously binding stop.
            resting = eligible & (outgoing <= tolerance) & (left > 0)
            reaction, _, _, sustained, _ = _enforce(
                owners,
                jnp.where(resting, 0, 1).astype(distance.dtype),
                matrix,
                identity,
                jnp.where(resting, change, 0),
                0.0,
            )
            increment = (reaction - previous) * left
            code = merge_status(check, sustained).code
            if diagnose:
                tied = jnp.sum(eligible & crossing, axis=1) > 1
                ambiguous = tied | (hit & (left <= tolerance * dt))[:, 0] | grazing
                code = jnp.where(ambiguous & (code == 0), 5, code)
            stalled = hit & (left >= remaining)
            code = jnp.where(stalled[:, 0], 3, code)
            return (
                jnp.where(code[:, None] != 0, 0, left),
                updated,
                outgoing,
                motion + (jump + 0.5 * increment) * left,
                impulses + jump + increment,
                jnp.where(hit, 1, had_activation),
                jnp.where(codes != 0, codes, code.astype(codes.dtype)),
                reaction,
                change + _product(matrix, reaction),
            )

        carry = (
            dt,
            gap,
            start,
            jnp.zeros_like(gap),
            jnp.zeros_like(gap),
            jnp.zeros_like(dt),
            jnp.zeros(gap.shape[0], dtype=gap.dtype),
            jnp.zeros_like(gap),
            change,
        )
        # The impulse cancels the closing speed at the bound. With
        # constant relative acceleration only another impulse can cause a return.
        if gap.shape[1] == 1:
            final = advance(carry)
        else:
            final = jax.lax.while_loop(
                lambda x: jnp.any(next_activation(x)[1]), advance, carry
            )
        motion, impulses, had_activation, codes = final[3:7]
        if diagnose:
            codes = jnp.where((codes == 0) & next_activation(final)[3], 5, codes)
        return motion, impulses, had_activation, codes

    motion, impulses, had_activation, codes = differentiate_activations(
        accumulate_impulses,
        gap,
        start,
        change,
        jacobian @ response,
        jnp.broadcast_to(dt, (gap.shape[0], 1)),
    )
    velocity = trial_state.v + _product(response, impulses)
    status = merge_status(
        status, make_status(codes, OPERATION_IDS["constraint_dynamics"])
    )
    hit = had_activation != 0
    displacement = 0.5 * dt * (initial_state.v + trial_state.v) + _product(
        response, motion
    )
    corrected = runtime.retract_configuration(initial_state.q, displacement)
    return shifted(
        trial_state, jnp.where(hit, corrected, trial_state.q), velocity
    ), status
