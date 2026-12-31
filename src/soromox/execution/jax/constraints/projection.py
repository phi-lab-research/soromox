"""Newton position corrections and momentum preserving velocity projection."""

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
from .equations import _constraint_kinematics, _product
from .solver import guard_response, separated


@jax.default_matmul_precision("highest")
def project_state(
    params: Parameters,
    state: State,
    owners: tuple,
    max_iterations: int,
    tolerance: float,
    *,
    projected_inertia_cache: InitialConstraintResponse | None = None,
) -> tuple[State, Status]:
    """Use tangent Newton corrections and a final velocity projection.

    Args:
        params: Physical fields.
        state: Initial guess.
        owners: Ordered declarations.
        max_iterations: Maximum position corrections per world.
        tolerance: Absolute position tolerance in each row's units.
        projected_inertia_cache: Optional destination for accepted inertia in a bilateral rollout.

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
        unilateral = jnp.asarray(
            [is_unilateral(x) for x in owners for _ in range(width(x))]
        )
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

        def correct(
            carry: tuple[Array, Array, Array], first: Array | bool = False
        ) -> tuple[Array, Array, Array]:
            """Take one tangent Newton step.

            Args:
                carry: Configuration, position errors and Jacobian.
                first: Preserve the tangent projection at initial closure.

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
                converged(gap)[:, None],
                jnp.where(first, delta - jax.lax.stop_gradient(delta), 0),
                delta,
            )
            q = runtime.retract_configuration(q, delta)
            return q, *_constraint_kinematics(
                params, replace_configuration_and_velocity(state, q, state.v), owners
            )

        initial = (state.q, *_constraint_kinematics(params, state, owners))
        if max_iterations == 1:
            return correct(initial, True)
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
            return jax.lax.cond(
                needed, lambda x: correct(x, index == 0), lambda x: x, carry
            )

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

    def project_velocity() -> tuple[Array, Status]:
        """Correct velocities using physical inertia at the accepted pose.

        Returns:
            Velocity increment and diagnostics.
        """
        response = jacobian.swapaxes(1, 2)
        if state.v.shape[1] > 1:
            response, inertia_status = inertia_response(
                params,
                replace_configuration_and_velocity(state, q, state.v),
                jacobian,
                projected_inertia_cache=projected_inertia_cache,
            )
        dv, _, _, check, _ = _enforce(
            owners, gap, jacobian, response, _product(jacobian, state.v), 0.0
        )
        if state.v.shape[1] > 1:
            check = merge_status(inertia_status, check)
        return dv, check

    if is_unilateral(owners[0]) and guard_response(state, jacobian):
        dv, check = jax.lax.cond(
            separated(gap),
            lambda: (
                jnp.zeros_like(state.v),
                make_status(jnp.zeros_like(gap[:, 0], dtype=jnp.int32)),
            ),
            project_velocity,
        )
    else:
        dv, check = project_velocity()
    ok = converged(gap)
    return replace_configuration_and_velocity(state, q, state.v + dv), merge_status(
        check, make_status(jnp.where(ok, 0, 3), OPERATION_IDS["constraint_dynamics"])
    )
