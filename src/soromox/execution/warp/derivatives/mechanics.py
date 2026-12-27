"""Record differentiable pose, virtual work and inertia expressions for Warp."""

from collections.abc import Sequence
from typing import Any

import numpy as np

from .... import model as sm
from ...actuation.layout import span_layout
from ...derivatives import DifferentiableQuery
from ...mechanics import TERM_NAMES, layout
from ...mechanics import serial as s
from ...mechanics.queries import (
    DERIVED_MATRICES,
    EFFORT_QUERIES,
    ENERGIES,
    FORCE_COMPONENTS,
)
from ...mechanics.strain import strain_map
from ...queries import UnsupportedQueryError
from ..math.expressions import ExpressionGraph, cross, positive, sqrt
from ..math.expressions.graph import Scalar
from ..math.expressions.spatial import configuration_rate
from . import integration
from .forward_dynamics import ForwardDynamicsStage, record_linear_solve
from .inverse_dynamics import (
    eval_frame_jacobian,
    eval_frame_poses,
    eval_mass_site,
    record_recursive_dynamics,
)


def _terms(
    graph: ExpressionGraph,
    plan: layout.Dynamics,
    p: np.ndarray,
    q: np.ndarray,
    v: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Scalar, Scalar]:
    """Assemble symbolic inertia, forces and potential energies for one world.

    Args:
        graph: Graph receiving frame Jacobians and their directional derivatives.
        plan: Joint, mass site and quadrature layout.
        p: Packed physical parameters, starting with world gravity in m/s².
        q: Generalized configuration at the evaluation point.
        v: Generalized velocities in model order.

    Returns:
        Inertia matrix (nv, nv), Coriolis, gravity, passive and damping
        vectors (nv,), then elastic and gravitational energies in joules.
        Passive force already includes the damping contribution.
    """
    path = plan.path
    num_dofs = len(v)
    mass = np.zeros((num_dofs, num_dofs), object)
    coriolis = np.zeros(num_dofs, object)
    gravity = np.zeros(num_dofs, object)
    reduced = q[len(q) - num_dofs :]
    passive = plan.impedance[:, 1:] @ np.r_[reduced, v] - plan.impedance[:, 0]
    damping = plan.impedance[:, 1 + num_dofs :] @ v
    preload = plan.impedance[:, 0].astype(object)
    rest_energy = plan.rest_energy
    gravitational = 0.0
    for j, _, offset in plan.joints:
        rest, k, d, armature = p[offset : offset + 4]
        passive[j] += k * (reduced[j] - rest) + d * v[j]
        mass[j, j] += armature
        damping[j] += d * v[j]
        preload[j] += k * rest
        rest_energy += 0.5 * k * rest**2
    for node, pose, site in zip(
        path.targets, eval_frame_poses(path, p, q), plan.sites, strict=True
    ):
        pose, m, tensor = eval_mass_site(path, p, reduced, node, pose, site, passive)
        rotation = pose[:3, :3]
        gravitational -= m * (pose[:3, 3] @ p[:3])
        jac = eval_frame_jacobian(graph, pose, q, num_dofs)
        bias = graph.jvp(q, jac, tangent=configuration_rate(q, v)) @ v
        a, b = jac[:3], jac[3:]
        omega = a @ v
        world = rotation @ tensor @ rotation.T
        mass += a.T @ world @ a + (b.T @ b) * m
        gravity -= (b.T @ p[:3]) * m
        coriolis += (
            a.T @ (world @ bias[:3] + cross(omega, world @ omega))
            + (b.T @ bias[3:]) * m
        )
    elastic = passive - damping
    return (
        mass,
        coriolis,
        gravity,
        passive,
        damping,
        0.5 * (reduced @ (elastic - preload)) + rest_energy,
        gravitational,
    )


def _actuation(
    graph: ExpressionGraph,
    model: sm.Model,
    params: dict[tuple, np.ndarray],
    q: np.ndarray,
    z: np.ndarray,
    control: dict[tuple, np.ndarray] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Project joint efforts and tendon tensions into generalized forces.

    Args:
        graph: Graph used to differentiate tendon shortening.
        model: Mechanism defining actuator order and state slices.
        params: Symbolic parameters keyed by model, entity and field.
        q: Generalized configuration of the mechanism.
        z: Continuous filter values in actuator state order.
        control: Command expressions by actuator, or None for zero commands.

    Returns:
        Generalized force vector and continuous actuator rates per second.

    Raises:
        UnsupportedQueryError: If a drive specifies command or effort limits.
    """
    num_dofs = model.num_generalized_velocities
    force = np.zeros(num_dofs, object)
    rates = []
    for drive in model.spec.actuators:
        target = drive.transmission
        u = control[model, drive, "u"][0] if control else 0.0
        if drive.command_ranges or drive.effort_ranges:
            raise UnsupportedQueryError(
                "Warp products through bounded efforts are unavailable"
            )
        if isinstance(target, sm.Tendon):
            u = positive(u)
        if drive.command_filter:
            old = z[model[drive].actuator_state.start]
            rates.append((u - old) / params[model, drive, "time_constant"].item())
            u = old
        if isinstance(target, sm.JointEffort):
            force[model[target.joint].layout.v.start] += (
                u * params[model, drive, "gear"].item()
            )
        else:
            coordinate = 0.0
            for span in target.route.elements:
                plan = span_layout(model, span)
                length = params[model, plan.link, "length"].item()
                ref = params[model, plan.link, "reference_strain"]
                for node, basis in zip(plan.nodes, plan.basis, strict=True):
                    weight, distance, y, z0, dy, dz, sign = node
                    strain = ref + basis.T @ q[plan.q]
                    slope = np.array([0.0, dy, dz], object)
                    offset = np.array([0.0, y, z0], object) + slope * (
                        distance * length
                    )
                    tangent = (strain[3:] + cross(strain[:3], offset)) * sign + slope
                    coordinate -= length * weight * sqrt(tangent @ tangent)
            for j, direction in enumerate(np.eye(num_dofs)):
                force[j] += (
                    positive(u)
                    * graph.jvp(
                        q, coordinate, tangent=configuration_rate(q, direction)
                    ).item()
                )
    return force, np.asarray(rates, object)


def record(
    graph: ExpressionGraph,
    binding: DifferentiableQuery,
    values: dict[str, Any],
    stages: Sequence[ForwardDynamicsStage],
    boundaries: list[tuple[list[int], list[int]]],
) -> Sequence[np.ndarray | Scalar]:
    """Construct a world-independent recording in input and result field order.

    Args:
        graph: Scalar operation interning table.
        binding: Selected operation.
        values: Symbolic operands and fixed frame selection.
        stages: Numerical solves captured in evaluation order.
        boundaries: Receives residual and acceleration slots for each solve.

    Returns:
        Symbolic arrays in the order used to flatten the primal result.

    Raises:
        UnsupportedQueryError: If the query lacks a rule, frame coordinates vary across worlds or
            an actuator has command or effort limits.
    """
    run = binding.runtime
    model = run.models[0]
    name = binding.name
    state, params = values["state"], values["params"]
    q, v, z, time = (
        state[model, None, key] for key in ("q", "v", "actuator_state", "time")
    )
    if name == "strain":
        link, basis = strain_map(model, values["target"], run.num_worlds)
        if not np.all(basis == basis[:1]):
            raise UnsupportedQueryError("Warp strain requires shared samples")
        return [
            params[model, link.spec, "reference_strain"] + basis[0] @ q[link.layout.q]
        ]
    kinematic = name in ("forward_kinematics", "jacobian")
    plan = None if kinematic else layout.dynamics(model, run.num_worlds)
    path = (
        s.kinematics(model, run.num_worlds, values["target"])
        if kinematic
        else plan.path
    )
    if not np.all(path.coordinates == path.coordinates[:1]):
        raise UnsupportedQueryError("Warp products require shared frame coordinates")
    packed = np.concatenate([params[k].ravel() for k in path.fields])
    if kinematic:
        poses = eval_frame_poses(path, packed, q)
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
        q: np.ndarray, v: np.ndarray, z: np.ndarray
    ) -> tuple[np.ndarray | Scalar, ...]:
        """Build the requested mechanical outputs at a trial state.

        Args:
            q: Generalized configuration.
            v: Generalized velocity.
            z: Continuous actuator memory.

        Returns:
            Requested scalar or array terms in query order or, for a coupled rate,
            configuration rates, accelerations and actuator rates.
        """
        if name in EFFORT_QUERIES:
            return (
                record_recursive_dynamics(
                    graph,
                    plan,
                    packed,
                    q,
                    v,
                    values["acceleration"],
                    inertia_only=name == "inertia_product",
                ),
            )
        if name in ("forward_dynamics", "state_derivative", "step"):
            force, zdot = _actuation(graph, model, params, q, z, values.get("control"))
            external = values.get("external_force")
            if external is not None:
                force += external
            if stages:
                stage = stages[len(boundaries)]
                fixed = graph.input(stage.acceleration)
                residual = force - record_recursive_dynamics(
                    graph, plan, packed, q, v, fixed
                )
                slots = [graph.scalar(x).index for x in residual]
                a = graph.input(stage.acceleration)
                boundaries.append((slots, [x.index for x in a]))
            elif run.forward_dynamics_solver == "recursive":
                a = record_recursive_dynamics(
                    graph, plan, packed, q, v, np.zeros_like(v), effort=force
                )
            else:
                mass, c, g, p, *_ = _terms(graph, plan, packed, q, v)
                a = record_linear_solve(mass, force - c - g - p)
            return (
                (a,)
                if name == "forward_dynamics"
                else (configuration_rate(q, v), a, zdot)
            )
        mass, c, g, p, d, elastic, gravity = _terms(graph, plan, packed, q, v)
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
        raise UnsupportedQueryError(f"Unknown Warp derivative query: {name}")

    if name != "step":
        return rhs(q, v, z)
    owner = binding.operation.__self__

    def rates(current: tuple[np.ndarray, ...], index: int) -> tuple[np.ndarray, ...]:
        """Build the coupled rates for one symbolic state.

        Args:
            current: Trial clock, configuration, velocity and actuator memory.
            index: Rate slot, unused for symbolic storage.

        Returns:
            Configuration, velocity and actuator rates.
        """
        return rhs(*current[1:])

    return owner.operator.propose(
        (time, q, v, z),
        owner.dt,
        rates=rates,
        updates=integration,
        trial=lambda index: None,
    )
