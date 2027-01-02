"""Project proposed configurations and velocities onto the model constraints."""

from dataclasses import dataclass
from typing import Any

from ...model import CoordinateConstraint
from ..arrays import Parameters, State
from ..constraints import InitialConstraintResponse, is_unilateral
from ..status import Status


@dataclass(frozen=True, kw_only=True, eq=False)
class ConstrainedIntegrator:
    """Enforce constraints at the start, intermediate stages and end of a step.

    Args:
        projection_max_iterations: Maximum position corrections at each projection.
        projection_tolerance: Absolute violation allowed in each row's units.
    """

    projection_max_iterations: int = 8
    projection_tolerance: float | None = None

    def closed_loop(self, controller: Any, *, control_dt: float | None = None) -> Any:
        """Compose the plant with a prepared controller.

        Args:
            controller: Feedback bound to this plant.
            control_dt: Hold period or None for continuous feedback.

        Returns:
            A closed loop with its own timing contract.
        """
        return controller.bind(self, control_dt)

    def project_trial_state(
        self,
        params: Parameters,
        trial_state: State,
        status: Status | None = None,
        *,
        initial_state: State | None = None,
        initial_response: InitialConstraintResponse | None = None,
        projected_inertia_cache: InitialConstraintResponse | None = None,
    ) -> tuple[State, Status | None]:
        """Correct a proposed state to satisfy position and velocity constraints.

        At a step endpoint, use the starting state to locate any unilateral
        constraints that became active during the step. Projection preserves
        the proposed time and actuator state.

        Args:
            params: Physical parameters at the current stage.
            trial_state: Candidate state, including stage time and actuator memory.
            status: Previous failures in this step.
            initial_state: Step start when correcting an endpoint, otherwise None.
            initial_response: First stage equations and physical response if available.
            projected_inertia_cache: Optional destination for physical inertia at the projected endpoint.

        Returns:
            Corrected state and diagnostics, preserving any earlier failure.
        """
        runtime = trial_state.runtime
        if not runtime.has_constraints:
            return trial_state, status
        owners = runtime.constraint_owners[runtime.models[0]]
        if (
            len(runtime.groups) == 1
            and runtime.models[0].num_generalized_velocities == 1
            and all(isinstance(owner, CoordinateConstraint) for owner in owners)
        ):
            lower_coordinate_limit = max(
                (x.target for x in owners if x.relation != "upper"),
                default=-float("inf"),
            )
            upper_coordinate_limit = min(
                (x.target for x in owners if x.relation != "lower"),
                default=float("inf"),
            )
            value, check = runtime._ops.constraints.project_coordinate_limits(
                trial_state,
                initial_state,
                lower_coordinate_limit,
                upper_coordinate_limit,
            )
        elif initial_state is not None and any(
            is_unilateral(row)
            for rows in runtime.constraint_owners.values()
            for row in rows
        ):
            corrected_state, impulse_status = (
                runtime._ops.constraints.resolve_constraint_activations(
                    params, initial_state, trial_state, initial_response
                )
            )
            value, projected = runtime.project_state(
                params,
                corrected_state,
                max_iterations=self.projection_max_iterations,
                tolerance=self.projection_tolerance,
                errors="return",
            )
            check = runtime._ops.merge_status(impulse_status, projected)
        else:
            value, check = runtime._project_state(
                params,
                trial_state,
                self.projection_max_iterations,
                self.projection_tolerance,
                projected_inertia_cache,
            )
        return value, check if status is None else runtime._ops.merge_status(
            status, check
        )
