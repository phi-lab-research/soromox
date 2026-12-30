"""Bind implicit derivative slots to forward dynamics stages."""

from collections.abc import Sequence
from typing import Any

import numpy as np

from ...derivatives import DifferentiableQuery
from ...mechanics import layout
from ..math.expressions import ExpressionGraph
from ..math.expressions.graph import Scalar
from ..mechanics.expressions.queries import eval_query
from ..mechanics.expressions.recursive import record_recursive_dynamics
from ..mechanics.inertia_solve import ForwardDynamicsStage


def record(
    graph: ExpressionGraph,
    binding: DifferentiableQuery,
    values: dict[str, Any],
    stages: Sequence[ForwardDynamicsStage],
    boundaries: list[tuple[list[int], list[int]]],
    num_activation_times: int,
) -> Sequence[np.ndarray | Scalar]:
    """Construct a world-independent recording in input and result field order.

    Args:
        graph: Scalar operation interning table.
        binding: Selected operation.
        values: Symbolic operands and fixed frame selection.
        stages: Numerical solves captured in evaluation order.
        boundaries: Receives residual and acceleration slots for each solve.
        num_activation_times: Number of impulse updates for the accepted step.

    Returns:
        Symbolic arrays in the order used to flatten the primal result.

    Raises:
        UnsupportedQueryError: If the query lacks a rule or
            an actuator has command or effort limits.
    """

    integrator = binding.operation.__self__ if binding.name == "step" else None

    def implicit_solve(
        dynamics_layout: layout.DynamicsLayout,
        packed_params: np.ndarray,
        q: np.ndarray,
        v: np.ndarray,
        force: np.ndarray,
    ) -> np.ndarray:
        """Hold the primal acceleration fixed when differentiating the residual.

        Args:
            dynamics_layout: Mass and motion layout.
            packed_params: Symbolic physical parameters.
            q: Trial configuration.
            v: Trial generalized velocities.
            force: Applied generalized effort.

        Returns:
            Independent acceleration slots for the next stage.
        """
        stage = stages[len(boundaries)]
        fixed = graph.input(stage.acceleration)
        residual = force - record_recursive_dynamics(
            graph,
            dynamics_layout,
            packed_params,
            q,
            v,
            fixed,
            dt=integrator.dt
            if integrator and integrator.uses_implicit_passive_forces
            else 0.0,
        )
        slots = [graph.scalar(x).index for x in residual]
        acceleration = graph.input(stage.acceleration)
        boundaries.append((slots, [x.index for x in acceleration]))
        return acceleration

    return eval_query(
        binding.runtime,
        graph,
        binding.name,
        values,
        integrator=integrator,
        num_activation_times=num_activation_times,
        implicit_solve=implicit_solve if stages else None,
    )
