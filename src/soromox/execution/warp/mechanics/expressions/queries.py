"""Bind scalar mechanics expressions once for a homogeneous batch."""

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from ....integration.fixed import FixedStepIntegrator
from ....mechanics import TERM_NAMES, layout, traversal
from ....mechanics.queries import (
    DERIVED_MATRICES,
    EFFORT_QUERIES,
    ENERGIES,
    FORCE_COMPONENTS,
)
from ....mechanics.strain import strain_map
from ....queries import UnsupportedQueryError
from ....runtime import ModelRuntime
from ...actuation.expressions import eval_actuation
from ...constraints.expressions import constrained_acceleration, project_trial
from ...integration import expressions as integration
from ...math.expressions import ExpressionGraph, linear_algebra
from ...math.expressions.graph import Scalar
from ...math.expressions.spatial import configuration_rate
from . import assembly
from .kinematics import eval_frame_jacobian, eval_frame_poses, pack_traversal
from .recursive import record_recursive_dynamics


def eval_query(
    runtime: ModelRuntime,
    graph: ExpressionGraph,
    name: str,
    values: dict[str, Any],
    *,
    integrator: FixedStepIntegrator | None = None,
    num_impacts: int = 0,
    implicit_solve: Callable[
        [layout.DynamicsLayout, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        np.ndarray,
    ]
    | None = None,
) -> Sequence[np.ndarray | Scalar]:
    """Build a query from symbolic operands and an optional implicit solve.

    Args:
        runtime: Homogeneous runtime providing the model and forward method.
        graph: Scalar expressions shared by all worlds.
        name: Mechanical query or coupled step.
        values: Symbolic inputs and static query options.
        integrator: Proposal operator and time increment for a step.
        num_impacts: Maximum number of impact times across the batch.
        implicit_solve: Supply the solved acceleration at each trial state.
            By default build the selected forward solve explicitly.

    Returns:
        Symbolic results in query order.

    Raises:
        UnsupportedQueryError: If the query or its sampling layout is unsupported.
        ValueError: If a step is requested without its integrator.
    """
    model = runtime.models[0]
    state, params = values["state"], values["params"]
    q, v, z, time = (
        state[model, None, key] for key in ("q", "v", "actuator_state", "time")
    )
    if name == "strain":
        link, basis = strain_map(model, values["target"], runtime.num_worlds)
        weights = graph.sample(basis)
        if link.layout.spatial_discretization.normalize_rotation:
            weights = weights.astype(object)
            weights[..., :3, :] /= params[model, link.spec, "length"].item()
        return [
            params[model, link.spec, "reference_strain"] + weights @ q[link.layout.q]
        ]
    kinematic = name in ("forward_kinematics", "jacobian")
    dynamics_layout = (
        None
        if kinematic
        else layout.build_dynamics_layout(
            model,
            runtime.num_worlds,
            reduce_rigid=False,
            frame_rows=runtime._frame_rows.get(model),
        )
    )
    motion_traversal = (
        traversal.kinematics(
            model, runtime.num_worlds, values["target"], runtime._frame_rows.get(model)
        )
        if kinematic
        else dynamics_layout.motion_traversal
    )
    packed = pack_traversal(graph, motion_traversal, params)
    if kinematic:
        poses = eval_frame_poses(motion_traversal, packed, q)
        if values.get("expressed_in") == "local":
            result = []
            for pose in poses:
                jac = eval_frame_jacobian(graph, pose, q, len(v))
                rotation = pose[:3, :3].T
                result.append(np.vstack((rotation @ jac[:3], rotation @ jac[3:])))
            return [np.stack(result)]
        return [
            np.stack(
                poses
                if name == "forward_kinematics"
                else [eval_frame_jacobian(graph, p, q, len(v)) for p in poses]
            )
        ]

    def rhs(
        q: np.ndarray, v: np.ndarray, z: np.ndarray, clock: np.ndarray
    ) -> tuple[np.ndarray | Scalar, ...]:
        """Build the requested mechanical outputs at a trial state.

        Args:
            q: Generalized configuration.
            v: Generalized velocity.
            z: Continuous actuator memory.
            clock: Trial clock for moving constraints.

        Returns:
            Requested scalar or array terms in query order or, for a coupled rate,
            configuration rates, accelerations and actuator rates.
        """
        if name in EFFORT_QUERIES:
            return (
                record_recursive_dynamics(
                    graph,
                    dynamics_layout,
                    packed,
                    q,
                    v,
                    values["acceleration"],
                    inertia_only=name == "inertia_product",
                ),
            )
        if name in ("forward_dynamics", "state_derivative", "step"):
            force, zdot = eval_actuation(
                graph, runtime, params, q, z, values.get("control")
            )
            external = values.get("external_force")
            if external is not None:
                force += external
            dt = (
                integrator.dt
                if integrator and integrator.uses_implicit_passive_forces
                else 0.0
            )
            if implicit_solve is not None:
                a = implicit_solve(dynamics_layout, packed, q, v, force)
            elif runtime.forward_dynamics_solver == "recursive":
                a = record_recursive_dynamics(
                    graph,
                    dynamics_layout,
                    packed,
                    q,
                    v,
                    np.zeros_like(v),
                    effort=force,
                    impedance_decomposition=integrator._impedance_decomposition(model)
                    if integrator
                    else None,
                    dt=dt,
                )
            else:
                mass, c, g, p, *_ = assembly.assemble(
                    graph, dynamics_layout, packed, q, v, dt
                )
                a = linear_algebra.record_linear_solve(mass, force - c - g - p)
            if runtime.has_constraints:

                def response(row: np.ndarray) -> np.ndarray:
                    """Apply the free inertia inverse to one Jacobian row.

                    Args:
                        row: Transposed constraint load.

                    Returns:
                        One acceleration response.
                    """
                    if runtime.forward_dynamics_solver == "recursive":
                        return (
                            record_recursive_dynamics(
                                graph,
                                dynamics_layout,
                                packed,
                                q,
                                v,
                                np.zeros_like(v),
                                effort=force + row,
                                dt=dt,
                                impedance_decomposition=integrator._impedance_decomposition(
                                    model
                                )
                                if integrator
                                else None,
                            )
                            - a
                        )
                    return linear_algebra.record_linear_solve(mass, row)

                a = constrained_acceleration(
                    runtime, graph, params, q, v, clock, a, response
                )
            return (
                (a,)
                if name == "forward_dynamics"
                else (configuration_rate(q, v), a, zdot)
            )
        mass, c, g, p, d, elastic, gravity = assembly.assemble(
            graph, dynamics_layout, packed, q, v
        )
        if name == "static_residual":
            return (g + p - d,)
        if name in DERIVED_MATRICES:
            rows = []
            for unit in np.eye(len(v)):
                if name == "stiffness_matrix":
                    rows.append(graph.jvp(q, p, tangent=configuration_rate(q, unit)))
                elif name == "damping_matrix":
                    rows.append(graph.jvp(v, d, tangent=unit))
                else:
                    rows.append(0.5 * graph.jvp(v, c, tangent=unit))
            return (np.array(rows, object).reshape(len(v), len(v)).T,)
        if name in FORCE_COMPONENTS or name in ENERGIES:
            kinetic = 0.5 * (v @ mass @ v)
            return (
                {
                    "elastic_force": p - d,
                    "damping_force": d,
                    "gravitational_energy": gravity,
                    "elastic_energy": elastic,
                    "kinetic_energy": kinetic,
                    "potential_energy": elastic + gravity,
                    "total_energy": kinetic + elastic + gravity,
                }[name],
            )
        terms = mass, c, g, p
        for key, term in zip(TERM_NAMES, terms, strict=True):
            if name == key:
                return (term,)
        if name == "dynamics_terms":
            return terms
        raise UnsupportedQueryError(f"Unknown Warp mechanical query: {name}")

    if name != "step":
        return rhs(q, v, z, time)
    if integrator is None:
        raise ValueError("A step requires a fixed step integrator")

    def inertia_response(
        configuration: np.ndarray, velocity: np.ndarray, row: np.ndarray
    ) -> np.ndarray:
        """Apply physical inertia for velocity projection.

        Args:
            configuration: Retracted configuration.
            velocity: Current tangent velocity.
            row: Constraint load.

        Returns:
            Velocity response.
        """
        if runtime.forward_dynamics_solver == "recursive":
            return record_recursive_dynamics(
                graph,
                dynamics_layout,
                packed,
                configuration,
                velocity,
                np.zeros_like(velocity),
                inertia_only=True,
                effort=row,
            )
        inertia = assembly.assemble(
            graph, dynamics_layout, packed, configuration, velocity
        )[0]
        return linear_algebra.record_linear_solve(inertia, row)

    initial = (time, q, v, z)
    if runtime.has_constraints:
        initial = project_trial(
            runtime,
            graph,
            params,
            initial,
            inertia_response,
            max_iterations=integrator.projection_max_iterations,
            tolerance=integrator.projection_tolerance,
        )

    def rates(current: tuple[np.ndarray, ...], index: int) -> tuple[np.ndarray, ...]:
        """Build the coupled rates for one symbolic state.

        Args:
            current: Trial clock, configuration, velocity and actuator memory.
            index: Rate slot, unused for symbolic storage.

        Returns:
            Configuration, velocity and actuator rates.
        """
        if runtime.has_constraints and current is not initial:
            current = project_trial(
                runtime,
                graph,
                params,
                current,
                inertia_response,
                max_iterations=integrator.projection_max_iterations,
                tolerance=integrator.projection_tolerance,
            )
        return rhs(*current[1:], current[0])

    candidate = integrator.operator.propose(
        initial,
        integrator.dt,
        rates=rates,
        updates=integration,
        trial=lambda index: None,
    )
    return (
        project_trial(
            runtime,
            graph,
            params,
            candidate,
            inertia_response,
            initial,
            max_iterations=integrator.projection_max_iterations,
            tolerance=integrator.projection_tolerance,
            num_impacts=num_impacts,
        )
        if runtime.has_constraints
        else candidate
    )
