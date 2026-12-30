"""Constraint data and common runtime entry points."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any, NamedTuple

from ...model import CoordinateConstraint, Model
from ..arrays import Control, Parameters, State
from ..queries import ErrorPolicy
from ..status import Status


def projection_tolerance(
    dtype: str, max_iterations: int, tolerance: float | None
) -> float:
    """Validate the projection budget and resolve the absolute row tolerance.

    Args:
        dtype: Runtime floating point precision.
        max_iterations: Maximum number of position corrections.
        tolerance: Optional absolute tolerance in each row's physical units.

    Returns:
        Positive tolerance for this precision.
    """
    if type(max_iterations) is not int or max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer")
    if tolerance is None:
        return 1.0e-11 if dtype == "float64" else 3.0e-5
    if isinstance(tolerance, bool) or not isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be finite and positive")
    return float(tolerance)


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
        operations: Backend implementing tangent and transpose products.
    """

    owners: tuple
    values: Any
    operations: Any = None

    def apply_jacobian(self, velocity: Any) -> Any:
        """Apply the physical rows to generalized velocities.

        Args:
            velocity: Tangent vectors in model order.

        Returns:
            Relative speeds in packed equation order.
        """
        if self.operations is None:
            raise TypeError("Request constraint equations for Jacobian products")
        return self.operations.product(self.values.jacobian, velocity, False)

    def apply_jacobian_transpose(self, multipliers: Any) -> Any:
        """Map reaction multipliers into generalized efforts.

        Args:
            multipliers: Packed row forces.

        Returns:
            Generalized efforts in tangent order.
        """
        if self.operations is None:
            raise TypeError("Request constraint equations for Jacobian products")
        return self.operations.product(self.values.jacobian, multipliers, True)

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


def collect_constraint_owners(model: Model) -> tuple:
    """Resolve bilateral rows first and include declared joint stops.

    Args:
        model: Bound mechanism.

    Returns:
        Physical owners with inequalities last in stable order.
    """
    spec = model.spec
    owners = [*spec.closures, *spec.constraints]
    for joint in spec.joints:
        for member in joint.motions or (joint,):
            if member.limits is not None:
                selector = joint.coordinate(motion=member if joint.motions else None)
                for side, bound in zip(("lower", "upper"), member.limits, strict=True):
                    owners.append(
                        CoordinateConstraint(
                            f"{joint.name}.{member.name}.{side}",
                            selector,
                            bound,
                            relation=side,
                        )
                    )
    return tuple(sorted(owners, key=is_unilateral))


def is_unilateral(owner: Any) -> bool:
    """Identify rows with nonnegative reaction multipliers.

    Args:
        owner: Physical declaration.

    Returns:
        Whether the row may release.
    """
    return getattr(owner, "relation", "equal") != "equal"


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
            self._ops.constraints.equations(params, state, owners),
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
        owners = self._constraints(params, state)
        tolerance = projection_tolerance(self.dtype, max_iterations, tolerance)
        if errors not in ("raise", "return"):
            raise ValueError("Invalid error policy")
        if all(isinstance(owner, CoordinateConstraint) for owner in owners):
            max_iterations = 1
        value, status = (
            self._ops.constraints.project(
                params, state, owners, max_iterations, tolerance
            )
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
        if isinstance(result, dict):
            return {
                model: value.acceleration for model, value in result.items()
            }, status
        return result.acceleration, status
