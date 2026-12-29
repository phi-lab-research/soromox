"""Assemble symbolic inertia, passive loads and energies at mass sites."""

import numpy as np

from ....mechanics import layout, traversal
from ...math.expressions import ExpressionGraph, cos, cross, positive, sin
from ...math.expressions.graph import Scalar
from ...math.expressions.spatial import configuration_rate
from .kinematics import eval_frame_jacobian, eval_frame_poses
from .strain_basis import eval_strain_basis


def eval_effective_inertia_correction(
    graph: ExpressionGraph,
    v: np.ndarray,
    passive_force: np.ndarray,
    dt: float,
) -> np.ndarray:
    """Record the implicit correction for a dense or local inertia block.

    Args:
        graph: Scalar recording for one world.
        v: Block velocities.
        passive_force: Passive loads evaluated at (q + h v, v).
        dt: Step duration in seconds.

    Returns:
        Columns of h D + h² K. Differentiating the shifted loads with
        respect to velocity includes the position contribution.
    """
    return (
        np.array(
            [graph.jvp(v, passive_force, tangent=dt * unit) for unit in np.eye(len(v))],
            dtype=object,
        )
        .reshape(len(v), len(v))
        .T
    )


def eval_armature_and_passive_terms(
    dynamics_layout: layout.DynamicsLayout,
    packed_params: np.ndarray,
    q: np.ndarray,
    v: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Scalar]:
    """Build joint armature and passive contributions for either solver.

    Args:
        dynamics_layout: Scalar joint offsets and coordinate impedance.
        packed_params: Physical fields in layout order.
        q: Configuration aligned with velocity indices.
        v: Generalized velocity.

    Returns:
        Armature, passive effort, damping, preload and reference energy.
    """
    passive_force = -dynamics_layout.coordinate_impedance[:, 0].astype(object)
    damping = np.zeros_like(v)
    coords = np.r_[q, v]
    for i, j in zip(
        *np.nonzero(dynamics_layout.coordinate_impedance[:, 1:]), strict=True
    ):
        effort = dynamics_layout.coordinate_impedance[i, j + 1] * coords[j]
        passive_force[i] += effort
        if j >= len(v):
            damping[i] += effort
    preload = dynamics_layout.coordinate_impedance[:, 0].astype(object)
    elastic_energy_offset = dynamics_layout.elastic_energy_offset
    joint_armature = np.zeros_like(v)
    for j, _, offset in dynamics_layout.scalar_joint_offsets:
        rest, k, d, joint_armature[j] = packed_params[offset : offset + 4]
        passive_force[j] += k * (q[j] - rest) + d * v[j]
        damping[j] += d * v[j]
        preload[j] += k * rest
        elastic_energy_offset += 0.5 * k * rest**2
    return joint_armature, passive_force, damping, preload, elastic_energy_offset


def eval_mass_site(
    motion_traversal: traversal.Traversal,
    packed_params: np.ndarray,
    aligned_q: np.ndarray,
    node: int,
    pose: np.ndarray,
    site: np.ndarray,
    passive_force: np.ndarray,
) -> tuple[np.ndarray, Scalar, np.ndarray]:
    """Evaluate mass properties and accumulate elastic loads at a site.

    Args:
        motion_traversal: Frame traversal.
        packed_params: Physical fields for one world.
        aligned_q: Configuration aligned with velocity indices.
        node: Target node.
        pose: World pose of the attachment.
        site: Material or body metadata.
        passive_force: Generalized passive loads to update.

    Returns:
        Center pose, mass and central inertia in local axes.
    """
    shape, field, length, fraction, weight, n, left, t, m, index, u, hi, wi = site
    field = int(field)
    rotation = pose[:3, :3]
    if shape == layout.BODY:
        m = packed_params[field]
        tensor = packed_params[field + 4 : field + 13].reshape(3, 3)
        pose = pose.copy()
        pose[:3, 3] += rotation @ packed_params[field + 1 : field + 4]
    else:
        ds = packed_params[int(length)] * weight
        rho = packed_params[field]

        def sample(
            start: int, i: int, ratio: float, packed_params: np.ndarray = packed_params
        ) -> Scalar:
            """Interpolate one profile at the current quadrature point.

            Args:
                start: First packed column of this profile.
                i: Left sample index within the profile.
                ratio: Fraction from the left to the right sample.
                packed_params: Symbolic parameter row bound at this point.

            Returns:
                Interpolated scalar, using a single sample at a knot.
            """
            k = int(start + i)
            return (
                packed_params[k] + (packed_params[k + 1] - packed_params[k]) * ratio
                if ratio
                else packed_params[k]
            )

        young, nu = [sample(field + 1 + j * m, index, u) for j in range(2)]
        base = field + 1 + 2 * m
        angle, dt = [sample(base + j * n, left, t) for j in range(2)]
        w = dt if shape == layout.CIRCLE else sample(base + 2 * n, left, t)
        if shape == layout.RECTANGLE:
            area = dt * w
            moment = area / 12
            t = 0.5 * (dt - positive(dt - w))
            perimeter = 2 * (dt + w - 2 * t)
            torsion = (
                4 * ((dt - t) * (w - t)) ** 2 * t / perimeter + perimeter * t**3 / 3
            )
        else:
            area = dt * w * np.pi
            moment = area / 4
            torsion = area * dt * dt * w * w / (dt * dt + w * w)
        iy, iz = moment * w * w, moment * dt * dt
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
        basis = eval_strain_basis(
            motion_traversal,
            motion_traversal.steps[node],
            fraction,
            packed_params[int(length)],
        )
        row = motion_traversal.steps[node]
        cell = slice(int(row[traversal.START]), int(row[traversal.STOP]))
        strain = basis @ aligned_q[cell]
        shear = young / (2 * (1 + nu))
        angular = axes @ np.diag([shear * torsion, young * iy, young * iz]) @ axes.T
        linear = np.diag([young, shear * 5 / 6, shear * 5 / 6]) * area
        passive_force[cell] += (
            basis.T @ np.r_[angular @ strain[:3], linear @ strain[3:]] * ds
        )
    return pose, m, tensor


def assemble(
    graph: ExpressionGraph,
    dynamics_layout: layout.DynamicsLayout,
    packed_params: np.ndarray,
    q: np.ndarray,
    v: np.ndarray,
    dt: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Scalar, Scalar]:
    """Assemble symbolic inertia, forces and potential energies for one world.

    Args:
        graph: Graph receiving frame Jacobians and their directional derivatives.
        dynamics_layout: Joint, mass site and quadrature layout.
        packed_params: Packed physical parameters, starting with world gravity in m/s².
        q: Generalized configuration at the evaluation point.
        v: Generalized velocities in model order.
        dt: Implicit interval for passive loads and inertia, or zero.

    Returns:
        Inertia matrix (nv, nv), Coriolis, gravity, passive and damping
        vectors (nv,), then elastic and gravitational energies in joules.
        Passive force already includes the damping contribution.
    """
    motion_traversal = dynamics_layout.motion_traversal
    num_dofs = len(v)
    mass = np.zeros((num_dofs, num_dofs), object)
    coriolis = np.zeros(num_dofs, object)
    gravity = np.zeros(num_dofs, object)
    aligned_q = q[len(q) - num_dofs :]
    if dt:
        aligned_q = aligned_q + dt * v
    joint_armature, passive_force, damping, preload, elastic_energy_offset = (
        eval_armature_and_passive_terms(dynamics_layout, packed_params, aligned_q, v)
    )
    np.fill_diagonal(mass, joint_armature)
    gravitational = 0.0
    for node, pose, site in zip(
        motion_traversal.targets,
        eval_frame_poses(motion_traversal, packed_params, q),
        dynamics_layout.mass_sites,
        strict=True,
    ):
        pose, m, tensor = eval_mass_site(
            motion_traversal, packed_params, aligned_q, node, pose, site, passive_force
        )
        rotation = pose[:3, :3]
        gravitational -= m * (pose[:3, 3] @ packed_params[:3])
        jac = eval_frame_jacobian(graph, pose, q, num_dofs)
        bias_acceleration = graph.jvp(q, jac, tangent=configuration_rate(q, v)) @ v
        a, b = jac[:3], jac[3:]
        omega = a @ v
        world = rotation @ tensor @ rotation.T
        mass += a.T @ world @ a + (b.T @ b) * m
        gravity -= (b.T @ packed_params[:3]) * m
        coriolis += (
            a.T @ (world @ bias_acceleration[:3] + cross(omega, world @ omega))
            + (b.T @ bias_acceleration[3:]) * m
        )
    if dt:
        mass += eval_effective_inertia_correction(graph, v, passive_force, dt)
    elastic = passive_force - damping
    return (
        mass,
        coriolis,
        gravity,
        passive_force,
        damping,
        0.5 * (aligned_q @ (elastic - preload)) + elastic_energy_offset,
        gravitational,
    )
