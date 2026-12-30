"""Locate and resolve unilateral constraint activations during a step."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax import Array

from ...arrays import Parameters, State
from ...constraints import (
    InitialConstraintResponse,
    is_unilateral,
    replace_configuration_and_velocity,
    width,
)
from ...status import OPERATION_IDS, Status
from ..mechanics.inertia_solve import inertia_response
from ..status import make_status, merge_status
from .active_set import _enforce
from .dynamics import recording_derivatives
from .equations import _constraint_kinematics, _product
from .solver import guard_response


def differentiate_activations(
    accumulate_impulses: Callable[..., tuple], *inputs: Array
) -> tuple:
    """Differentiate accumulated impulses without storing a fixed event tape.

    Args:
        accumulate_impulses: Dynamic loop returning integrated and total impulses, flags and codes.
        *inputs: Row gaps, relative motion, response matrix and step durations.
            Each input has one leading entry per world.

    Returns:
        Integrated and total impulses and the two diagnostic fields.
    """
    integrate = jax.custom_jvp(accumulate_impulses)

    @integrate.defjvp
    def differentiate(primals: tuple, tangents: tuple) -> tuple:
        """Expose a transposable linear map for the dynamic event sequence.

        Args:
            primals: Initial inputs in constraint space.
            tangents: Perturbations of the inputs.

        Returns:
            Primal result and the directional change in both impulse fields.
        """

        def perturbed(offsets: tuple) -> tuple:
            """Apply the same independent perturbation to each world.

            Args:
                offsets: One perturbation for each input without its world axis.

            Returns:
                Differentiable outputs and the full primal result.
            """
            result = accumulate_impulses(
                *(x + dx for x, dx in zip(primals, offsets, strict=True))
            )
            return result[:2], result

        # Forward differentiation supports a dynamic while loop. Sharing seeds
        # across independent worlds avoids a quadratic batch of cross-world zeros.
        zeros = tuple(jnp.zeros_like(x[0]) for x in primals)
        blocks, result = jax.jacfwd(perturbed, has_aux=True)(zeros)

        def product(row: tuple) -> Array:
            """Contract one output's sensitivity blocks with the input tangents.

            Args:
                row: Per-world derivatives of a single impulse field.

            Returns:
                Directional derivative in row order.
            """
            worlds, rows = row[0].shape[:2]
            return sum(
                jnp.einsum(
                    "wri,wi->wr",
                    block.reshape(worlds, rows, -1),
                    dx.reshape(worlds, -1),
                )
                for block, dx in zip(row, tangents, strict=True)
            )

        return result, (*map(product, blocks), *map(jnp.zeros_like, result[2:]))

    return integrate(*inputs)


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
    return replace_configuration_and_velocity(
        trial_state, jnp.clip(q, lower_coordinate_limit, upper_coordinate_limit), v
    ), make_status(
        jnp.where(valid[:, 0], jnp.where(ambiguous[:, 0], 5, 0), 3),
        OPERATION_IDS["constraint_dynamics"],
    )


def resolve_constraint_activations(
    params: Parameters,
    initial_state: State,
    trial_state: State,
    initial_response: InitialConstraintResponse | None = None,
) -> tuple[State, Status]:
    """Apply impulses when unilateral constraints become active during a step.

    Resolve constraints that activate together in one solve. Each impulse
    changes the remaining motion and can activate or release other bounds.

    Args:
        params: Mechanical inputs.
        initial_state: Consistent state at the interval start.
        trial_state: Proposed endpoint before projection.
        initial_response: Physical response and equations evaluated at the start.

    Returns:
        Endpoint corrected for the impulses and remaining motion, and diagnostics.
    """
    runtime = initial_state.runtime
    owners = runtime.constraint_owners[runtime.models[0]]
    if initial_response is not None and initial_response.equations is not None:
        gap, start, jacobian, _ = initial_response.equations
        response = initial_response.response
    else:
        gap, jacobian = _constraint_kinematics(params, initial_state, owners)
        start = _product(jacobian, initial_state.v)
        response = None
    _, end_jacobian = _constraint_kinematics(params, trial_state, owners)
    end = _product(end_jacobian, trial_state.v)
    dt = trial_state.time - initial_state.time
    change = (end - start) / jnp.where(dt > 0, dt, 1)
    tolerance = 256 * jnp.finfo(gap.dtype).eps
    status = make_status(jnp.zeros_like(gap[:, 0], dtype=jnp.int32))
    if response is None and not guard_response(initial_state, jacobian):
        response, status = inertia_response(params, initial_state, jacobian)
    elif response is None:
        # Interpolated speed is bounded by its endpoint values. A positive
        # endpoint gap alone would miss a crossing followed by separation.
        approach = jnp.maximum(0, -jnp.minimum(start, end)) * dt
        margin = tolerance * (1 + jnp.abs(gap) + approach)
        bilateral = sum(width(row) for row in owners if not is_unilateral(row))
        safe = jnp.all((gap - approach > margin)[:, bilateral:])
        response, status = jax.lax.cond(
            safe,
            lambda: (jnp.zeros_like(jacobian.swapaxes(1, 2)), status),
            lambda: inertia_response(params, initial_state, jacobian),
        )
    diagnose = recording_derivatives.get()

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

        unilateral = jnp.asarray(
            [is_unilateral(x) for x in owners for _ in range(width(x))]
        )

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
    return replace_configuration_and_velocity(
        trial_state, jnp.where(hit, corrected, trial_state.q), velocity
    ), status
