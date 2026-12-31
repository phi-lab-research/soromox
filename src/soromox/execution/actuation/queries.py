"""Dispatch projections and reuse the mechanical solve for continuous rates."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, NamedTuple

from ..arrays import Control, Parameters, State
from ..mechanics.queries import _validate_vector
from ..queries import ErrorPolicy, Query, UnsupportedQueryError
from .layout import unsupported as unsupported

if TYPE_CHECKING:
    from ...model import Model
    from ..constraints import InitialConstraintResponse
    from ..integration.fixed import FixedStepIntegrator
    from ..runtime import ModelRuntime
    from ..status import Status


class StateDerivative(NamedTuple):
    """Time derivative of the complete mechanical and actuator state."""

    q_dot: Any
    """Configuration rates in coordinate order."""
    v_dot: Any
    """Generalized accelerations in velocity order."""
    actuator_state_dot: Any
    """Continuous actuator rates, including command filter dynamics."""


class ActuationTerms(NamedTuple):
    """Native arrays for one model group in local world order."""

    generalized_force: Any
    """Projected effort plus the supplied external force in velocity order."""
    actuator_state_dot: Any
    """Continuous rates in actuator state order."""
    actuation_matrix: Any
    """Map from efforts to generalized forces, shape (W, nv, num_efforts)."""
    transmission_coordinates: Any
    """Signed displacements in effort order."""
    transmission_rates: Any
    """Power conjugate velocities in effort order."""
    actuator_efforts: Any
    """Limited actuator outputs in effort order."""


class _TransmissionQuery(Query):
    """Evaluate transmission coordinates, rates or the actuation matrix."""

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


class _ControlledActuationQuery(Query):
    """Evaluate actuator outputs or their projection into generalized forces."""

    def __call__(
        self,
        params: Parameters,
        state: State,
        control: Control | None = None,
        *,
        errors: ErrorPolicy = "raise",
    ) -> Any:
        """Evaluate the selected quantity for the applied commands.

        Args:
            params: Physical fields.
            state: Mechanical and actuator state.
            control: Commands, defaulting to zero.
            errors: Raise or return device status.

        Returns:
            Actuator outputs in channel order for ``actuator_efforts``, or their
            projection into velocity order for ``actuation_force``.
        """
        return evaluate(self, params, state, control, None, errors)


class _PlantStateDerivativeQuery(Query):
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


_QUERY_TYPES = {
    "actuation_matrix": _TransmissionQuery,
    "transmission_coordinates": _TransmissionQuery,
    "transmission_rates": _TransmissionQuery,
    "actuator_efforts": _ControlledActuationQuery,
    "actuation_force": _ControlledActuationQuery,
    "state_derivative": _PlantStateDerivativeQuery,
}
OPERATIONS = tuple(_QUERY_TYPES)


def bind(runtime: ModelRuntime, name: str, evaluator: Callable) -> Query:
    """Bind an actuator query.

    Args:
        runtime: Prepared runtime.
        name: Public query name.
        evaluator: Native projection function.

    Returns:
        Callable with the operation's operand signature.

    Raises:
        UnsupportedQueryError: If the name has no actuator binding.
    """
    try:
        cls = _QUERY_TYPES[name]
    except KeyError:
        raise UnsupportedQueryError(f"Unknown actuation query: {name}") from None
    return cls(runtime, name, evaluator)


def project(
    runtime: ModelRuntime,
    params: Parameters,
    state: State,
    control: Control | None,
    external_force: Any = None,
    *,
    compute_efforts: bool = True,
    stage: Any = None,
) -> tuple[dict[Model, ActuationTerms], Status]:
    """Evaluate each model group with its own physical layout.

    Args:
        runtime: World grouping and backend.
        params: Physical fields.
        state: Input state.
        control: Commands, or zero.
        external_force: Optional added load.
        compute_efforts: Apply commands, filters and effort bounds.
        stage: Optional private storage for a fixed integration stage.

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
    if compute_efforts:
        runtime.query("actuator_efforts")
    op = runtime.query("actuation_matrix")
    if stage is not None:
        return op.evaluate(
            params,
            state,
            control,
            external_force,
            compute_efforts=compute_efforts,
            stage=stage,
        )
    return op.evaluate(
        params, state, control, external_force, compute_efforts=compute_efforts
    )


def evaluate(
    query: Query,
    params: Parameters,
    state: State,
    control: Control | None,
    external_force: Any,
    errors: ErrorPolicy,
    *,
    implicit_integrator: FixedStepIntegrator | None = None,
    stage: Any = None,
    initial_response: InitialConstraintResponse | None = None,
) -> Any:
    """Select the requested result and check diagnostics at the host boundary.

    Args:
        query: Bound operation.
        params: Physical fields.
        state: Input state.
        control: Commands, or zero.
        external_force: Additional load for the acceleration solve.
        errors: Host or device error handling.
        implicit_integrator: Bound method for implicit passive forces, otherwise None.
        stage: Optional private storage for a fixed integration stage.
        initial_response: Optional destination for the response used by events.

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
        compute_efforts=name
        in ("actuator_efforts", "actuation_force", "state_derivative"),
        stage=stage,
    )

    def select(field: str) -> Any:
        """Select the requested quantity in each model group.

        Args:
            field: Attribute of the projection result.

        Returns:
            Single native array or arrays keyed by model.
        """
        values = {model: getattr(terms, field) for model, terms in groups.items()}
        return next(iter(values.values())) if len(values) == 1 else values

    if name == "state_derivative":
        acceleration, solve_status = run.query("forward_dynamics")._execute(
            params,
            state,
            generalized_input=select("generalized_force"),
            initial_response=initial_response,
            implicit_integrator=implicit_integrator,
            errors="return",
            workspace=None if stage is None else stage.workspace,
            out=None if stage is None else stage.acceleration,
            status=None if stage is None else status,
        )
        if solve_status is not status:
            status = run._ops.merge_status(status, solve_status)
        if stage is None:
            configuration_rates = run._ops.configuration_rates(state)
        else:
            configuration_rates = run._ops.configuration_rates(
                state, out=stage.configuration_rates
            )
        value = StateDerivative(
            configuration_rates, acceleration, select("actuator_state_dot")
        )
    else:
        value = select("generalized_force" if name == "actuation_force" else name)
    if errors == "return":
        return value, status
    status.raise_if_failed()
    return value


def resolve(
    runtime: ModelRuntime, name: str, mechanics: Callable, projection: Callable
) -> Query:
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
