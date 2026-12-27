"""Record differentiable pose, virtual work and inertia expressions for Warp."""

from collections.abc import Sequence
from typing import Any

import numpy as np

from .... import model as sm
from ...actuation.layout import span_layout
from ...derivatives import DifferentiableQuery
from ...mechanics import TERM_NAMES, layout
from ...mechanics import serial as s
from ...mechanics.queries import DERIVED_MATRICES, ENERGIES, FORCE_COMPONENTS
from ...mechanics.strain import strain_map
from ...queries import UnsupportedQueryError
from ..math.expressions import ExpressionGraph, cos, cross, exp_se3, positive, sin, sqrt
from ..math.expressions.graph import Scalar
from ..math.expressions.spatial import (
    configuration_rate,
    normalize_configuration,
)
from . import integration


def _basis(path: s.Traversal, row: np.ndarray, f: Scalar) -> np.ndarray:
    """Evaluate the strain basis within one backbone cell.

    Args:
        path: Serial traversal with one strain component per coordinate.
        row: Cell limits, degree and column range in the traversal.
        f: Dimensionless position along the link, possibly symbolic.

    Returns:
        A (6, nq) map from coordinates to strain increments, angular first.
    """
    n = int(row[s.DEGREE])
    start = int(row[s.START])
    x = 2 * (f * row[s.CELLS] - row[s.CELL]) - 1
    values = [1.0, x]
    for k in range(1, n):
        values.append(((2 * k + 1) * x * values[-1] - k * values[-2]) / (k + 1))
    basis = np.zeros((6, len(path.components)), object)
    for j in range(start, int(row[s.STOP])):
        basis[path.components[j], j] = values[(j - start) % (n + 1)]
    return basis


def _frames(path: s.Traversal, packed: np.ndarray, q: np.ndarray) -> list[np.ndarray]:
    """Compose mounts, joint motions and fourth order Magnus increments.

    Args:
        path: Traversal with shared material frame coordinates across worlds.
        packed: Symbolic parameters in traversal field order.
        q: Generalized configuration for one world.

    Returns:
        One (4, 4) transform from each target frame to world coordinates
        in target order, with translation in meters.
    """
    reduced = q[len(q) - len(path.components) :]
    poses = [np.eye(4, dtype=object)]
    for i, row in enumerate(path.steps[1:], 1):
        field = int(row[s.FIELD])
        kind = row[s.KIND]
        if kind == s.FIXED:
            motion = row[s.POSE :].reshape(4, 4)
        elif kind == s.FREE:
            x, y, z, w = normalize_configuration(q)[:4]
            skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], object)
            motion = np.eye(4, dtype=object)
            motion[:3, :3] += 2 * (skew * w + skew @ skew)
            motion[:3, 3] = q[4:7]
        elif kind == s.PLANAR:
            c, b = cos(q[0]), sin(q[0])
            motion = np.eye(4, dtype=object)
            motion[:2, :2] = [[c, -b], [b, c]]
            motion[:2, 3] = q[1:3]
        elif kind == s.BACKBONE:
            length = packed[field]
            end = path.coordinates[0, i]
            if row[s.METRIC]:
                end = end / length
            lo, hi = row[s.LOWER], row[s.UPPER]
            span = positive(end - lo) - positive(end - hi)
            h = length * span
            a, b = [
                packed[field + 1 : field + 7]
                + _basis(path, row, lo + span * f) @ reduced
                for f in (0.21132486540518713, 0.7886751345948129)
            ]
            bracket = np.r_[
                cross(a[:3], b[:3]), cross(a[:3], b[3:]) + cross(a[3:], b[:3])
            ]
            motion = exp_se3((a + b) * (0.5 * h) + bracket * ((3**0.5 / 12) * h * h))
        else:
            xi = np.zeros(6, object)
            start = 3 if kind == s.PRISMATIC else 0
            xi[start : start + 3] = (
                packed[field : field + 3] * reduced[int(row[s.START])]
            )
            motion = exp_se3(xi)
        poses.append(poses[int(row[s.PARENT])] @ motion)
    return [poses[i] for i in path.targets]


def _jacobian(
    graph: ExpressionGraph, pose: np.ndarray, q: np.ndarray, num_dofs: int
) -> np.ndarray:
    """Convert variations of a target pose into a geometric Jacobian.

    Args:
        graph: Owner of the symbolic pose and configuration.
        pose: Homogeneous transform from target to world.
        q: Generalized configuration in storage order.
        num_dofs: Velocity width, excluding the extra quaternion coordinate.

    Returns:
        A (6, nv) matrix mapping generalized velocities to world angular
        velocity and target origin velocity, in rad/s and m/s respectively.
    """
    result = np.empty((6, num_dofs), object)
    for i, seed in enumerate(np.eye(num_dofs)):
        variation = graph.jvp(q, pose, tangent=configuration_rate(q, seed))
        spin = variation[:3, :3] @ pose[:3, :3].T
        result[:3, i] = spin[[2, 0, 1], [1, 2, 0]]
        result[3:, i] = variation[:3, 3]
    return result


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
        path.targets, _frames(path, p, q), plan.sites, strict=True
    ):
        shape, field, length, fraction, weight, n, left, t, m, index, u, hi, wi = site
        field = int(field)
        rotation = pose[:3, :3]
        if shape == layout.BODY:
            m = p[field]
            tensor = p[field + 4 : field + 13].reshape(3, 3)
            pose = pose.copy()
            pose[:3, 3] += rotation @ p[field + 1 : field + 4]
        else:
            ds = p[int(length)] * weight
            rho = p[field]

            def sample(start: int, i: int, ratio: float, p: np.ndarray = p) -> Scalar:
                """Interpolate one profile at the current quadrature point.

                Args:
                    start: First packed column of this profile.
                    i: Left sample index within the profile.
                    ratio: Fraction from the left to the right sample.
                    p: Symbolic parameter row bound at this point.

                Returns:
                    Interpolated scalar, using a single sample at a knot.
                """
                k = int(start + i)
                return p[k] + (p[k + 1] - p[k]) * ratio if ratio else p[k]

            young, nu = [sample(field + 1 + j * m, index, u) for j in range(2)]
            base = field + 1 + 2 * m
            angle, h = [sample(base + j * n, left, t) for j in range(2)]
            w = h if shape == layout.CIRCLE else sample(base + 2 * n, left, t)
            if shape == layout.RECTANGLE:
                area = h * w
                moment = area / 12
                t = 0.5 * (h - positive(h - w))
                perimeter = 2 * (h + w - 2 * t)
                torsion = (
                    4 * ((h - t) * (w - t)) ** 2 * t / perimeter + perimeter * t**3 / 3
                )
            else:
                area = h * w * np.pi
                moment = area / 4
                torsion = area * h * h * w * w / (h * h + w * w)
            iy, iz = moment * w * w, moment * h * h
            if hi > 0:
                cavity = hi * wi
                if shape == layout.RECTANGLE:
                    ti = min(hi, wi) * 0.5
                    perimeter = 2 * (hi + wi - 2 * ti)
                    torsion -= (
                        4 * ((hi - ti) * (wi - ti)) ** 2 * ti / perimeter
                        + perimeter * ti**3 / 3
                    )
                    factor = cavity / 12
                else:
                    cavity *= np.pi
                    torsion -= cavity * hi * hi * wi * wi / (hi * hi + wi * wi)
                    factor = cavity / 4
                area -= cavity
                iy -= factor * wi**2
                iz -= factor * hi**2
            m = area * rho * ds
            c, b = cos(angle), sin(angle)
            axes = np.array([[1.0, 0.0, 0.0], [0.0, c, -b], [0.0, b, c]], object)
            tensor = (axes @ np.diag([iy + iz, iy, iz]) @ axes.T) * (rho * ds)
            basis = _basis(path, path.steps[node], fraction)
            strain = basis @ reduced
            shear = young / (2 * (1 + nu))
            angular = axes @ np.diag([shear * torsion, young * iy, young * iz]) @ axes.T
            linear = np.diag([young, shear * 5 / 6, shear * 5 / 6]) * area
            passive += basis.T @ np.r_[angular @ strain[:3], linear @ strain[3:]] * ds
        gravitational -= m * (pose[:3, 3] @ p[:3])
        jac = _jacobian(graph, pose, q, num_dofs)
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


def _solve(matrix: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Record elimination and back substitution on private copies.

    Args:
        matrix: Positive definite generalized inertia of shape (nv, nv).
        rhs: Net generalized force of shape (nv,).

    Returns:
        Symbolic generalized accelerations in velocity order.
    """
    a, b = matrix.copy(), rhs.copy()
    for i in range(len(b)):
        for j in range(i + 1, len(b)):
            ratio = a[j, i] / a[i, i]
            b[j] -= ratio * b[i]
            a[j, i + 1 :] -= a[i, i + 1 :] * ratio
    for i in reversed(range(len(b))):
        b[i] = (b[i] - a[i, i + 1 :] @ b[i + 1 :]) / a[i, i]
    return b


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
    graph: ExpressionGraph, binding: DifferentiableQuery, values: dict[str, Any]
) -> Sequence[np.ndarray | Scalar]:
    """Construct a world-independent recording in input and result field order.

    Args:
        graph: Scalar operation interning table.
        binding: Selected operation.
        values: Symbolic operands and fixed frame selection.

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
        poses = _frames(path, packed, q)
        if values.get("expressed_in") == "local":
            result = []
            for pose in poses:
                jac = _jacobian(graph, pose, q, len(v))
                rotation = pose[:3, :3].T
                result.append(np.vstack((rotation @ jac[:3], rotation @ jac[3:])))
            return [np.stack(result)]
        return [
            np.stack(
                poses
                if name == "forward_kinematics"
                else [_jacobian(graph, p, q, len(v)) for p in poses]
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
        if name == "inertia_product":
            return (mass @ values["acceleration"],)
        if name in ("inverse_dynamics", "recursive_inverse_dynamics"):
            return (mass @ values["acceleration"] + c + g + p,)
        if name not in (
            "forward_dynamics",
            "recursive_forward_dynamics",
            "state_derivative",
            "step",
        ):
            raise UnsupportedQueryError(f"Unknown Warp derivative query: {name}")
        force, zdot = _actuation(graph, model, params, q, z, values.get("control"))
        external = values.get("external_force")
        if external is not None:
            force += external
        a = _solve(mass, force - c - g - p)
        return (
            (a,)
            if name in ("forward_dynamics", "recursive_forward_dynamics")
            else (configuration_rate(q, v), a, zdot)
        )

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
