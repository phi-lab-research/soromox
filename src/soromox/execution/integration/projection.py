"""Shared trial state handling for fixed and adaptive integrators."""

from dataclasses import dataclass

from ...model import CoordinateConstraint
from ..arrays import Parameters, State
from ..constraints import is_unilateral
from ..status import Status


@dataclass(frozen=True, kw_only=True, eq=False)
class ConstrainedIntegrator:
    """Enforce geometry before evaluating rates and accepting a proposal.

    Args:
        projection_max_iterations: Maximum position corrections at each projection.
        projection_tolerance: Absolute violation allowed in each row's units.
    """

    projection_max_iterations: int = 8
    projection_tolerance: float | None = None

    def project_trial(
        self,
        params: Parameters,
        trial: State,
        status: Status | None = None,
        *,
        initial: State | None = None,
    ) -> tuple[State, Status | None]:
        """Project mechanical fields and retain earlier diagnostics.

        Args:
            params: Physical parameters at the current stage.
            trial: Candidate state, including stage time and actuator memory.
            status: Previous failures in this step.
            initial: Accepted start for impact localization at an endpoint.

        Returns:
            Corrected state and sticky diagnostics.
        """
        runtime = trial.runtime
        if not runtime.has_constraints:
            return trial, status
        owners = runtime.constraint_owners[runtime.models[0]]
        if (
            len(runtime.groups) == 1
            and runtime.models[0].num_generalized_velocities == 1
            and all(isinstance(owner, CoordinateConstraint) for owner in owners)
        ):
            lower = max(
                (x.target for x in owners if x.relation != "upper"),
                default=-float("inf"),
            )
            upper = min(
                (x.target for x in owners if x.relation != "lower"),
                default=float("inf"),
            )
            value, check = runtime._ops.constraints.project_interval(
                trial, initial, lower, upper
            )
        elif initial is not None and any(
            is_unilateral(row)
            for rows in runtime.constraint_owners.values()
            for row in rows
        ):
            impact, impulse_status = runtime._ops.constraints.resolve_impact(
                params, initial, trial
            )
            value, projected = runtime.project_state(
                params,
                impact,
                max_iterations=self.projection_max_iterations,
                tolerance=self.projection_tolerance,
                errors="return",
            )
            check = runtime._ops.merge_status(impulse_status, projected)
        else:
            value, check = runtime.project_state(
                params,
                trial,
                max_iterations=self.projection_max_iterations,
                tolerance=self.projection_tolerance,
                errors="return",
            )
        return value, check if status is None else runtime._ops.merge_status(
            status, check
        )
