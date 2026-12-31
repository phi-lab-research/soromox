"""Physical equations, row owners and tangent products."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple

from ...model import CoordinateConstraint, Model
from ..arrays import State


class EquationBlock(NamedTuple):
    """Position, velocity, tangent Jacobian and acceleration bias for a row range."""

    position_error: Any
    velocity_error: Any
    jacobian: Any
    acceleration_bias: Any


@dataclass
class InitialConstraintResponse:
    """Carry physical data at the accepted start of a step.

    Attributes:
        inertia: Physical inertia and columns at the projected configuration.
        use_implicit_layout: Group coupled motions for the next implicit stage.
        equations: Kinematic rows at the accepted initial state.
        response: Inverse inertia applied to the transposed Jacobian, omitted for implicit stages.
    """

    equations: EquationBlock | None = None
    response: Any = None
    inertia: Any = None
    use_implicit_layout: bool = False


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


def replace_configuration_and_velocity(state: State, q: Any, v: Any) -> State:
    """Return a state with the supplied configuration and generalized velocity.

    Args:
        state: State for one model across all its worlds.
        q: New generalized coordinates, with shape (W, nq).
        v: New generalized velocities, with shape (W, nv).

    Returns:
        A new state that references q and v and shares the original time
        and actuator state arrays. No arrays are copied or modified.
    """
    return type(state)(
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
