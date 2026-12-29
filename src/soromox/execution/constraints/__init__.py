"""Constraint data and common runtime entry points."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any, NamedTuple

from ..arrays import Control, Parameters, State
from ..queries import ErrorPolicy, UnsupportedQueryError
from ..status import Status


class EquationBlock(NamedTuple):
    """Position, velocity, tangent Jacobian and acceleration bias for a row range."""

    position_error: Any
    velocity_error: Any
    jacobian: Any
    acceleration_bias: Any


@dataclass(frozen=True)
class ConstraintRows:
    """Associate packed device rows with their physical owners.

    Args:
        owners: Constraints in row order.
        values: Packed equations or reaction multipliers.
    """

    owners: tuple
    values: Any

    def __getitem__(self, owner: Any) -> Any:
        """Select all rows belonging to one declaration.

        Args:
            owner: Constraint handle.

        Returns:
            A block of equations or reaction multipliers with world axis intact.
        """
        start = 0
        for entry in self.owners:
            stop = start + width(entry)
            if entry is owner:
                if isinstance(self.values, EquationBlock):
                    return EquationBlock(*(x[:, start:stop] for x in self.values))
                return self.values[:, start:stop]
            start = stop
        raise KeyError(owner)


def width(owner: Any) -> int:
    """Count physical rows before rank reduction.

    Args:
        owner: Constraint declaration.

    Returns:
        Number of scalar equations.
    """
    return {"point": 3, "weld": 6}.get(getattr(owner, "kind", None), 1)


class ConstraintResult(NamedTuple):
    """Corrected acceleration, row reactions, generalized reaction and independent row count."""

    acceleration: Any
    reactions: ConstraintRows
    generalized_force: Any
    rank: Any
    """Independent active equations per world before regularization."""
    num_dependent_rows: Any
    """Redundant active rows per world. Individual reaction values can be
    ambiguous when positive. Use generalized_force for the net reaction."""


def shifted(state: State, q: Any, v: Any) -> State:
    """Change mechanical coordinates while preserving the clock and drive state.

    Args:
        state: Original state.
        q: Configuration after retraction.
        v: Tangent velocity.

    Returns:
        Independent state container with shared unmodified leaves.
    """
    return State(
        state.runtime,
        {
            key: {"q": q, "v": v}.get(key[2], value)
            for key, value in state._leaves.items()
        },
    )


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
            raise UnsupportedQueryError("Bind constraint equations per model group")
        spec = next(iter(self.groups)).spec
        return (*spec.closures, *spec.constraints)

    def constraint_equations(self, params: Parameters, state: State) -> ConstraintRows:
        """Evaluate all rows, including redundant equations, away from closure.

        Args:
            params: Physical fields.
            state: Trial configuration and velocities.

        Returns:
            Packed equations indexed by constraint handle. Point errors are in
            world metres and weld rotation errors are in first frame radians.
        """
        owners = self._constraints(params, state)
        return ConstraintRows(
            owners, self._ops.constraints.equations(params, state, owners)
        )

    def project_state(
        self,
        params: Parameters,
        state: State,
        *,
        iterations: int = 8,
        errors: ErrorPolicy = "raise",
    ) -> Any:
        """Retract position corrections, then project velocity at the final pose.

        Args:
            params: Physical fields.
            state: Initial guess.
            iterations: Maximum position corrections.
            errors: Raise on the host or return per-world status.

        Returns:
            Corrected state, with diagnostics in return mode.
        """
        owners = self._constraints(params, state)
        if iterations < 1 or errors not in ("raise", "return"):
            raise ValueError("Expected positive iterations and a valid error policy")
        value, status = (
            self._ops.constraints.project(params, state, owners, iterations)
            if owners
            else (state, self.status())
        )
        if errors == "return":
            return value, status
        status.raise_if_failed()
        return value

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
        """Return the acceleration and reactions for simultaneous bilateral equations.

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
        result, status = self._ops.constraints.dynamics(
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
        result, status = self._ops.constraints.dynamics(
            params, state, self._constraints(params, state), 0.0, **options
        )
        return result.acceleration, status
