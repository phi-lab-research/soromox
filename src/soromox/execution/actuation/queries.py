"""Dispatch projections and reuse the mechanical solve for continuous rates."""

from __future__ import annotations

from typing import Any, NamedTuple

from ..arrays import Control, Parameters, State
from ..mechanics.queries import _validate_vector
from ..queries import ErrorPolicy, Query
from .layout import unsupported as unsupported

OPERATIONS = (
    "actuation_matrix",
    "actuation_force",
    "transmission_coordinates",
    "transmission_rates",
    "state_derivative",
)


class StateDerivative(NamedTuple):
    """World rows of configuration, velocity and continuous actuator rates."""

    q_dot: Any
    v_dot: Any
    actuator_state_dot: Any


class Projection(Query):
    """Map scalar efforts to generalized forces."""

    def __call__(
        self, params: Parameters, state: State, *, errors: ErrorPolicy = "raise"
    ) -> Any:
        """Compute a transmission quantity.

        Args:
            params: Physical fields.
            state: Current configuration and velocity.
            errors: Raise or return device status.

        Returns:
            Matrix or scalar coordinates and rates in effort order.
        """
        return evaluate(self, params, state, None, None, errors)


class Force(Query):
    """Project instantaneous actuator efforts."""

    def __call__(
        self,
        params: Parameters,
        state: State,
        control: Control | None = None,
        *,
        errors: ErrorPolicy = "raise",
    ) -> Any:
        """Compute generalized actuation force.

        Args:
            params: Physical fields.
            state: Mechanical and actuator state.
            control: Commands, defaulting to zero.
            errors: Raise or return device status.

        Returns:
            Generalized forces in velocity order.
        """
        return evaluate(self, params, state, control, None, errors)


class Derivative(Query):
    """Evaluate the continuous plant and actuator rates together."""

    def __call__(
        self,
        params: Parameters,
        state: State,
        control: Control | None = None,
        *,
        external_force: Any = None,
        errors: ErrorPolicy = "raise",
    ) -> Any:
        """Compute time derivatives without advancing the state.

        Args:
            params: Physical fields.
            state: Current state including filter values.
            control: Commands, defaulting to zero.
            external_force: Additional generalized effort.
            errors: Raise or return device status.

        Returns:
            StateDerivative, optionally paired with diagnostics.
        """
        return evaluate(self, params, state, control, external_force, errors)


def bind(runtime, name, evaluator):
    """Bind an actuator query.

    Args:
        runtime: Prepared runtime.
        name: Public query name.
        evaluator: Native projection function.

    Returns:
        Callable with the operation's operand signature.
    """
    cls = {"state_derivative": Derivative, "actuation_force": Force}.get(
        name, Projection
    )
    return cls(runtime, name, evaluator)


def project(runtime, params, state, control, external_force=None, *, geometry=False):
    """Evaluate each model group with its own physical layout.

    Args:
        runtime: World grouping and backend.
        params: Physical fields.
        state: Input state.
        control: Commands, or zero.
        external_force: Optional added load.
        geometry: Skip command and filter evaluation.

    Returns:
        Per-model force, rates, matrix, coordinates and diagnostics.
    """
    for data, cls in ((params, Parameters), (state, State), (control, Control)):
        if data is None and cls is Control:
            continue
        if not isinstance(data, cls):
            raise TypeError(f"Expected {cls.__name__}")
        if data.runtime is not runtime:
            raise ValueError("Operands must belong to this runtime")
    if external_force is not None:
        _validate_vector(runtime, "external_force", external_force)
    op = runtime.query("actuation_matrix")
    return op.evaluate(params, state, control, external_force, geometry)


def evaluate(query, params, state, control, external_force, errors):
    """Select the requested result and check diagnostics at the host boundary.

    Args:
        query: Bound operation.
        params: Physical fields.
        state: Input state.
        control: Commands, or zero.
        external_force: Additional load for the acceleration solve.
        errors: Host or device error handling.

    Returns:
        Native result in world order, optionally with status.
    """
    if errors not in ("raise", "return"):
        raise ValueError("Choose errors='raise' or errors='return'")
    run, name = query.runtime, query.name
    groups, status = project(
        run,
        params,
        state,
        control,
        external_force,
        geometry=name
        in ("actuation_matrix", "transmission_coordinates", "transmission_rates"),
    )

    def select(index):
        values = {m: g[index] for m, g in groups.items()}
        return next(iter(values.values())) if len(values) == 1 else values

    if name == "state_derivative":
        acceleration, solve_status = run.query("forward_dynamics")._execute(
            params,
            state,
            generalized_input=select(0),
            errors="return",
            workspace=None,
            out=None,
            status=None,
        )
        status = run._ops.merge_status(status, solve_status)
        velocity = state.v if len(groups) == 1 else {m: state[m].v for m in groups}
        value = StateDerivative(velocity, acceleration, select(1))
    else:
        value = select(
            {
                "actuation_force": 0,
                "actuation_matrix": 2,
                "transmission_coordinates": 3,
                "transmission_rates": 4,
            }[name]
        )
    if errors == "return":
        return value, status
    status.raise_if_failed()
    return value


def resolve(runtime, name, mechanics, projection):
    """Select the backend operation at binding.

    Args:
        runtime: Prepared world groups.
        name: Requested operation.
        mechanics: Native mechanical resolver.
        projection: Native actuation resolver.

    Returns:
        Bound query.
    """
    if name not in OPERATIONS:
        return mechanics(runtime, name)
    if name == "state_derivative":
        runtime.query("forward_dynamics")
    return bind(
        runtime,
        name,
        projection(runtime)
        if name == "actuation_matrix"
        else runtime.query("actuation_matrix").evaluate,
    )
