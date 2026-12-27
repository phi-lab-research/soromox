"""Record local motion and transpose wrench recursions for one world."""

import numpy as np

from ...mechanics import layout
from ...mechanics import serial as s
from ..math.expressions import ExpressionGraph, cos, cross, exp_se3, positive, sin
from ..math.expressions.graph import Scalar
from ..math.expressions.spatial import (
    configuration_rate,
    left_jacobian_columns,
    normalize_configuration,
)
from .forward_dynamics import record_block_elimination


def _strain_basis(path: s.Traversal, row: np.ndarray, f: Scalar) -> np.ndarray:
    """Evaluate the strain basis within one backbone cell.

    Args:
        path: Serial traversal with one strain component per coordinate.
        row: Cell limits, degree and column range in the traversal.
        f: Dimensionless position along the link, possibly symbolic.

    Returns:
        A six-row map from the local cell coordinates to strain increments, angular first.
    """
    n = int(row[s.DEGREE])
    start = int(row[s.START])
    x = 2 * (f * row[s.CELLS] - row[s.CELL]) - 1
    values = [1.0, x]
    for k in range(1, n):
        values.append(((2 * k + 1) * x * values[-1] - k * values[-2]) / (k + 1))
    basis = np.zeros((6, int(row[s.STOP]) - start), object)
    for j in range(start, int(row[s.STOP])):
        basis[path.components[j], j - start] = values[(j - start) % (n + 1)]
    return basis


def _relative_motion(
    path: s.Traversal, packed: np.ndarray, q: np.ndarray
) -> tuple[list[np.ndarray], dict[int, np.ndarray]]:
    """Compose mounts, joint motions and fourth order Magnus increments.

    Args:
        path: Traversal with shared material frame coordinates across worlds.
        packed: Symbolic parameters in traversal field order.
        q: Generalized configuration for one world.

    Returns:
        Local transforms starting with identity and the Magnus increments by node.
    """
    reduced = q[len(q) - len(path.components) :]
    poses = [np.eye(4, dtype=object)]
    increments = {}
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
            cell = reduced[int(row[s.START]) : int(row[s.STOP])]
            a, b = [
                packed[field + 1 : field + 7]
                + _strain_basis(path, row, lo + span * f) @ cell
                for f in (0.21132486540518713, 0.7886751345948129)
            ]
            bracket = np.r_[
                cross(a[:3], b[:3]), cross(a[:3], b[3:]) + cross(a[3:], b[:3])
            ]
            increments[i] = (a + b) * (0.5 * h) + bracket * ((3**0.5 / 12) * h * h)
            motion = exp_se3(increments[i])
        else:
            xi = np.zeros(6, object)
            start = 3 if kind == s.PRISMATIC else 0
            xi[start : start + 3] = (
                packed[field : field + 3] * reduced[int(row[s.START])]
            )
            motion = exp_se3(xi)
        poses.append(motion)
    return poses, increments


def eval_frame_jacobian(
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


def eval_frame_poses(
    path: s.Traversal, packed: np.ndarray, q: np.ndarray
) -> list[np.ndarray]:
    """Compose the local motions in parent order.

    Args:
        path: Frame traversal.
        packed: Physical fields for one world.
        q: Generalized configuration.

    Returns:
        World poses in target order.
    """
    poses, _ = _relative_motion(path, packed, q)
    for i, row in enumerate(path.steps[1:], 1):
        poses[i] = poses[int(row[s.PARENT])] @ poses[i]
    return [poses[i] for i in path.targets]


def eval_mass_site(
    path: s.Traversal,
    p: np.ndarray,
    reduced: np.ndarray,
    node: int,
    pose: np.ndarray,
    site: np.ndarray,
    passive: np.ndarray,
) -> tuple[np.ndarray, Scalar, np.ndarray]:
    """Evaluate mass properties and accumulate elastic loads at a site.

    Args:
        path: Frame traversal.
        p: Physical fields for one world.
        reduced: Configuration aligned with velocity indices.
        node: Target node.
        pose: World pose of the attachment.
        site: Material or body metadata.
        passive: Generalized passive loads to update.

    Returns:
        Center pose, mass and central inertia in local axes.
    """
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
        basis = _strain_basis(path, path.steps[node], fraction)
        row = path.steps[node]
        cell = slice(int(row[s.START]), int(row[s.STOP]))
        strain = basis @ reduced[cell]
        shear = young / (2 * (1 + nu))
        angular = axes @ np.diag([shear * torsion, young * iy, young * iz]) @ axes.T
        linear = np.diag([young, shear * 5 / 6, shear * 5 / 6]) * area
        passive[cell] += basis.T @ np.r_[angular @ strain[:3], linear @ strain[3:]] * ds
    return pose, m, tensor


def _world_motion(pose: np.ndarray, motion: np.ndarray) -> np.ndarray:
    """Transform a motion to world axes about the world origin.

    Args:
        pose: Parent frame pose in the world.
        motion: One or more columns of angular and linear motion in the parent frame.

    Returns:
        Spatial motion in world coordinates.
    """
    rot = pose[:3, :3]
    spin = rot @ motion[:3]
    return np.concatenate((spin, rot @ motion[3:] + cross(pose[:3, 3], spin)))


def record_recursive_dynamics(
    graph: ExpressionGraph,
    plan: layout.Dynamics,
    packed_params: np.ndarray,
    q: np.ndarray,
    v: np.ndarray,
    a: np.ndarray,
    *,
    inertia_only: bool = False,
    effort: np.ndarray | None = None,
) -> np.ndarray:
    """Transport local velocities and accelerations and pull back site wrenches.

    Args:
        graph: Scalar recording for one world.
        plan: Mass sites and serial motions.
        packed_params: Packed physical parameters.
        q: Configuration in storage order.
        v: Velocity in tangent coordinates.
        a: Prescribed acceleration, zero when solving for acceleration.
        inertia_only: Omit velocity, gravity and passive loads.
        effort: Applied effort for explicit differentiation of elimination.

    Returns:
        Required effort or, given applied effort, the solved acceleration.
    """
    path = plan.path
    reduced = q[len(q) - len(v) :]
    poses, increments = _relative_motion(path, packed_params, q)
    velocity = np.zeros((len(poses), 6), object)
    acceleration = np.zeros_like(velocity)
    columns = {}
    ranges = {}
    for i, row in enumerate(path.steps[1:], 1):
        parent = int(row[s.PARENT])
        motion = poses[i]
        base = poses[parent]
        poses[i] = base @ motion
        velocity[i] = velocity[parent]
        acceleration[i] = acceleration[parent]
        first, stop = int(row[s.START]), int(row[s.STOP])
        if row[s.KIND] in (s.FREE, s.PLANAR):
            # Uniform gravity and internal loads are invariant to translation
            # and constant linear velocity. Choose an inertial frame coincident
            # with the root and matching its instantaneous translation rate.
            # Keep all acceleration columns, including linear acceleration.
            free = row[s.KIND] == s.FREE
            stop = 6 if free else 3
            poses[i][:3, 3] = base[:3, 3]
            local = np.eye(6, dtype=object) if free else np.eye(6, dtype=object)[:, 2:5]
            basis = _world_motion(base, local)
            columns[i] = basis
            ranges[i] = slice(0, stop)
            acceleration[i] += basis @ a[:stop]
            if not inertia_only:
                angular = 3 if free else 1
                velocity[i] += basis[:, :angular] @ v[:angular]
            continue
        if first == stop:
            continue
        sl = slice(first, stop)
        x = reduced[sl]
        if row[s.KIND] == s.BACKBONE:
            # Differentiate the six Magnus coordinates, then reuse the
            # same tangent weights across all columns of this increment.
            xi = increments[i]
            directions = np.column_stack(
                [graph.jvp(x, xi, tangent=seed) for seed in np.eye(stop - first)]
            )
            local = left_jacobian_columns(graph, xi, directions)
        else:
            # A revolute or prismatic increment has a constant screw in
            # its parent frame. Keep the axis symbolic for parameter edits.
            offset = int(row[s.FIELD])
            start = 3 if row[s.KIND] == s.PRISMATIC else 0
            local = np.zeros((6, 1), object)
            local[start : start + 3, 0] = packed_params[offset : offset + 3]
        basis = _world_motion(base, local)
        columns[i] = basis
        ranges[i] = sl
        acceleration[i] += basis @ a[sl]
        if not inertia_only:
            delta = basis @ v[sl]
            velocity[i] += delta
            u = velocity[parent]
            if row[s.KIND] == s.BACKBONE:
                derivative = graph.jvp(x, local, tangent=v[sl])
                acceleration[i] += _world_motion(base, derivative @ v[sl])
            acceleration[i, :3] += cross(u[:3], delta[:3])
            acceleration[i, 3:] += cross(u[:3], delta[3:]) + cross(u[3:], delta[:3])
    passive = -plan.impedance[:, 0].astype(object)
    coords = np.r_[reduced, v]
    for i, j in zip(*np.nonzero(plan.impedance[:, 1:]), strict=True):
        passive[i] += plan.impedance[i, j + 1] * coords[j]
    armature = np.zeros_like(v)
    for j, _, offset in plan.joints:
        rest, k, d, armature[j] = packed_params[offset : offset + 4]
        passive[j] += k * (reduced[j] - rest) + d * v[j]
    wrench = np.zeros_like(velocity)
    sites = []
    for node, site in zip(path.targets, plan.sites, strict=True):
        pose, m, tensor = eval_mass_site(
            path, packed_params, reduced, node, poses[node], site, passive
        )
        r = pose[:3, 3]
        inertia = pose[:3, :3] @ tensor @ pose[:3, :3].T
        if effort is not None:
            sites.append((r, m, inertia))
        omega = velocity[node, :3]
        alpha = acceleration[node, :3]
        linear = acceleration[node, 3:] + cross(alpha, r)
        if not inertia_only:
            linear += (
                cross(omega, velocity[node, 3:] + cross(omega, r)) - packed_params[:3]
            )
        force = linear * m
        moment = inertia @ alpha + cross(omega, inertia @ omega) + cross(r, force)
        wrench[node] += np.r_[moment, force]
    loads = armature * a
    if not inertia_only:
        loads += passive
    for i in reversed(range(1, len(poses))):
        if i in columns:
            loads[ranges[i]] += columns[i].T @ wrench[i]
        wrench[int(path.steps[i, s.PARENT])] += wrench[i]
    if effort is None:
        return loads
    return record_block_elimination(path, columns, sites, armature, effort - loads)
