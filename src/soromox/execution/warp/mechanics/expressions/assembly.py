"""Assemble symbolic inertia, passive loads and energies at mass sites."""

import numpy as np

from ....mechanics import layout, traversal
from ...math.expressions import ExpressionGraph, cos, cross, positive, sin
from ...math.expressions.graph import Scalar
from ...math.expressions.spatial import configuration_rate
from .kinematics import eval_frame_jacobian, eval_frame_poses
from .strain_basis import eval_strain_basis


def passive_step_matrix(
    graph: ExpressionGraph,
    v: np.ndarray,
    passive: np.ndarray,
    h: float,
) -> np.ndarray:
    """Record the implicit correction for a dense or local inertia block.

    Args:
        graph: Scalar recording for one world.
        v: Block velocities.
        passive: Passive loads evaluated at (q + h v, v).
        h: Step duration in seconds.

    Returns:
        Columns of h D + h² K. Differentiating the shifted loads with
        respect to velocity includes the position contribution.
    """
    return (
        np.array(
            [graph.jvp(v, passive, tangent=h * unit) for unit in np.eye(len(v))],
            dtype=object,
        )
        .reshape(len(v), len(v))
        .T
    )


def eval_joint_terms(
    dynamics: layout.Dynamics, packed_params: np.ndarray, q: np.ndarray, v: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Scalar]:
    """Build joint armature and passive contributions for either solver.

    Args:
        dynamics: Joint indices and linear impedance.
        packed_params: Physical fields in layout order.
        q: Configuration aligned with velocity indices.
        v: Generalized velocity.

    Returns:
        Armature, passive effort, damping, preload and reference energy.
    """
    passive = -dynamics.impedance[:, 0].astype(object)
    damping = np.zeros_like(v)
    coords = np.r_[q, v]
    for i, j in zip(*np.nonzero(dynamics.impedance[:, 1:]), strict=True):
        effort = dynamics.impedance[i, j + 1] * coords[j]
        passive[i] += effort
        if j >= len(v):
            damping[i] += effort
    preload = dynamics.impedance[:, 0].astype(object)
    rest_energy = dynamics.rest_energy
    armature = np.zeros_like(v)
    for j, _, offset in dynamics.joints:
        rest, k, d, armature[j] = packed_params[offset : offset + 4]
        passive[j] += k * (q[j] - rest) + d * v[j]
        damping[j] += d * v[j]
        preload[j] += k * rest
        rest_energy += 0.5 * k * rest**2
    return armature, passive, damping, preload, rest_energy


def eval_mass_site(
    path: traversal.Traversal,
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
        basis = eval_strain_basis(path, path.steps[node], fraction, p[int(length)])
        row = path.steps[node]
        cell = slice(int(row[traversal.START]), int(row[traversal.STOP]))
        strain = basis @ reduced[cell]
        shear = young / (2 * (1 + nu))
        angular = axes @ np.diag([shear * torsion, young * iy, young * iz]) @ axes.T
        linear = np.diag([young, shear * 5 / 6, shear * 5 / 6]) * area
        passive[cell] += basis.T @ np.r_[angular @ strain[:3], linear @ strain[3:]] * ds
    return pose, m, tensor


def assemble(
    graph: ExpressionGraph,
    dynamics: layout.Dynamics,
    p: np.ndarray,
    q: np.ndarray,
    v: np.ndarray,
    dt: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Scalar, Scalar]:
    """Assemble symbolic inertia, forces and potential energies for one world.

    Args:
        graph: Graph receiving frame Jacobians and their directional derivatives.
        dynamics: Joint, mass site and quadrature layout.
        p: Packed physical parameters, starting with world gravity in m/s².
        q: Generalized configuration at the evaluation point.
        v: Generalized velocities in model order.
        dt: Implicit interval for passive loads and inertia, or zero.

    Returns:
        Inertia matrix (nv, nv), Coriolis, gravity, passive and damping
        vectors (nv,), then elastic and gravitational energies in joules.
        Passive force already includes the damping contribution.
    """
    path = dynamics.path
    num_dofs = len(v)
    mass = np.zeros((num_dofs, num_dofs), object)
    coriolis = np.zeros(num_dofs, object)
    gravity = np.zeros(num_dofs, object)
    reduced = q[len(q) - num_dofs :]
    if dt:
        reduced = reduced + dt * v
    armature, passive, damping, preload, rest_energy = eval_joint_terms(
        dynamics, p, reduced, v
    )
    np.fill_diagonal(mass, armature)
    gravitational = 0.0
    for node, pose, site in zip(
        path.targets, eval_frame_poses(path, p, q), dynamics.sites, strict=True
    ):
        pose, m, tensor = eval_mass_site(path, p, reduced, node, pose, site, passive)
        rotation = pose[:3, :3]
        gravitational -= m * (pose[:3, 3] @ p[:3])
        jac = eval_frame_jacobian(graph, pose, q, num_dofs)
        bias_acceleration = graph.jvp(q, jac, tangent=configuration_rate(q, v)) @ v
        a, b = jac[:3], jac[3:]
        omega = a @ v
        world = rotation @ tensor @ rotation.T
        mass += a.T @ world @ a + (b.T @ b) * m
        gravity -= (b.T @ p[:3]) * m
        coriolis += (
            a.T @ (world @ bias_acceleration[:3] + cross(omega, world @ omega))
            + (b.T @ bias_acceleration[3:]) * m
        )
    if dt:
        mass += passive_step_matrix(graph, v, passive, dt)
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
