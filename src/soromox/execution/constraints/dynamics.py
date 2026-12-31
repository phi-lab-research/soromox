"""Shared runtime interface for constrained motion."""

from __future__ import annotations

from math import isfinite
from typing import Any

from ...model import CoordinateConstraint, Model
from ..arrays import Control, Parameters, State
from ..queries import ErrorPolicy
from ..status import Status
from .equations import ConstraintRows, InitialConstraintResponse
from .projection import projection_tolerance


class ConstrainedDynamics:
    """Share validation and enforcement between queries and integration stages."""

    def _constraints(self, params: Parameters, state: State) -> tuple:
        """Resolve declarations in physical row order.

        Args:
            params: Physical fields.
            state: Trial configuration and velocities.

        Returns:
            Ordered owners for this runtime.
        """
        self._check_live()
        if params.runtime is not self or state.runtime is not self:
            raise ValueError("Expected operands on this runtime")
        if len(self.groups) != 1:
            return tuple(
                row for rows in self.constraint_owners.values() for row in rows
            )
        return self.constraint_owners[next(iter(self.groups))]

    def constraint_equations(
        self, params: Parameters, state: State
    ) -> ConstraintRows | dict[Model, ConstraintRows]:
        """Evaluate all rows, including redundant equations, away from closure.

        Args:
            params: Physical fields.
            state: Trial configuration and velocities.

        Returns:
            Packed equations indexed by constraint handle. Point errors are in
            world metres and weld rotation errors are in first frame radians.
        """
        owners = self._constraints(params, state)
        if len(self.groups) > 1:
            return self._ops.constraints.group_equations(params, state)
        return ConstraintRows(
            owners,
            self._ops.constraints.evaluate_equations(params, state, owners),
            self._ops.constraints,
        )

    def project_state(
        self,
        params: Parameters,
        state: State,
        *,
        max_iterations: int = 8,
        tolerance: float | None = None,
        errors: ErrorPolicy = "raise",
    ) -> Any:
        """Retract position corrections, then project velocity at the final pose.

        Args:
            params: Physical fields.
            state: Initial guess.
            max_iterations: Maximum position corrections per world.
            tolerance: Absolute position error allowed in each row's units.
                Defaults to 1e-11 for float64 and 3e-5 for float32.
            errors: Raise on the host or return per-world status.

        Returns:
            Corrected state, with diagnostics in return mode.
        """
        if errors not in ("raise", "return"):
            raise ValueError("Invalid error policy")
        value, status = self._project_state(params, state, max_iterations, tolerance)
        if errors == "return":
            return value, status
        status.raise_if_failed()
        return value

    def _project_state(
        self,
        params: Parameters,
        state: State,
        max_iterations: int,
        tolerance: float | None,
        projected_inertia_cache: InitialConstraintResponse | None = None,
    ) -> tuple[State, Status]:
        """Project one state, optionally retaining inertia for the next stage.

        Args:
            params: Physical fields held throughout the step.
            state: Trial state.
            max_iterations: Bound on position corrections.
            tolerance: Absolute position tolerance or the runtime default.
            projected_inertia_cache: Stores physical inertia at the projected pose for the next step.

        Returns:
            Projected state and per-world diagnostics.
        """
        owners = self._constraints(params, state)
        tolerance = projection_tolerance(self.dtype, max_iterations, tolerance)
        if all(isinstance(owner, CoordinateConstraint) for owner in owners):
            max_iterations = 1
        if not owners:
            return state, self.status()
        options = (
            {}
            if projected_inertia_cache is None
            else {"projected_inertia_cache": projected_inertia_cache}
        )
        return self._ops.constraints.project_state(
            params, state, owners, max_iterations, tolerance, **options
        )

    def constraint_dynamics(
        self,
        params: Parameters,
        state: State,
        control: Control | None = None,
        *,
        external_force: Any = None,
        regularization: float = 0.0,
        errors: ErrorPolicy = "raise",
    ) -> Any:
        """Return acceleration and reactions for equalities and active bounds.

        Pass the same loads as for ``forward_dynamics``. The keyword-only
        ``regularization`` controls the diagonal compliance of the constraint solve.

        Args:
            params: Physical fields.
            state: Mechanical and actuator state.
            control: Command channels in actuator order.
            external_force: Additional generalized effort.
            regularization: Nonnegative diagonal added to the response matrix.
            errors: Raise on the host or return per-world status.

        Returns:
            Acceleration and forces with rank information and optional diagnostics.
        """
        if (
            not isfinite(regularization)
            or regularization < 0
            or errors not in ("raise", "return")
        ):
            raise ValueError("Invalid regularization or error policy")
        owners = self._constraints(params, state)
        if not owners:
            raise ValueError("Expected at least one constraint")
        query = self.query("forward_dynamics")
        force = query._generalized_force(params, state, control, external_force)
        result, status = self._ops.constraints.forward_dynamics(
            params, state, owners, regularization, generalized_input=force
        )
        if errors == "return":
            return result, status
        status.raise_if_failed()
        return result

    def _constrained_acceleration(
        self, params: Parameters, state: State, **options: Any
    ) -> tuple[Any, Status]:
        """Apply the bound mechanical response to all constraint loads.

        Args:
            params: Physical fields.
            state: Trial state.
            **options: Native solve arguments including the implicit step method.

        Returns:
            Acceleration and diagnostics.
        """
        result, status = self._ops.constraints.forward_dynamics(
            params, state, self._constraints(params, state), 0.0, **options
        )
        if isinstance(result, dict):
            return {
                model: value.acceleration for model, value in result.items()
            }, status
        return result.acceleration, status
