"""JAX combinations of explicit rates."""

from jax import Array

from ...actuation.queries import StateDerivative
from ...arrays import State
from ...integration.runge_kutta import RK4_WEIGHTS
from ...queries import UnsupportedQueryError
from .state_updates import candidate


def combine(
    state: State,
    dt: float,
    stages: list[StateDerivative],
    weights: tuple[float, ...],
    *,
    elapsed: float,
    out: State | None = None,
) -> State:
    """Apply stage weights to the original state.

    Args:
        state: Start of step.
        dt: Full step duration in seconds.
        stages: Coupled derivatives available so far.
        weights: Coefficients for the current trial or final update.
        elapsed: Time offset from the initial state in seconds.
        out: Must be None on JAX.

    Returns:
        Trial state in native precision with a normalized free root rotation.

    Raises:
        UnsupportedQueryError: If out is supplied.
    """

    if out is not None:
        raise UnsupportedQueryError("JAX does not accept out")

    def add(x: Array, i: int) -> Array:
        """Accumulate a single field with the requested weights.

        Args:
            x: Initial field value.
            i: Field index in each coupled rate.

        Returns:
            Updated field with its native shape.
        """
        if weights == RK4_WEIGHTS:
            a, b, c, d = stages
            return x + (dt / 6) * (a[i] + 2 * (b[i] + c[i]) + d[i])
        for weight, stage in zip(weights, stages, strict=True):
            if weight:
                x = x + (dt * weight) * stage[i]
        return x

    q = add(state.q, 0)
    if state.runtime.models[0].spec.root_joint.kind == "free":
        q = state.runtime._ops.apply_configuration_operation(
            q, q, "normalize", has_free_root=True
        )
    return candidate(state, q, add(state.v, 1), add(state.actuator_state, 2), elapsed)
