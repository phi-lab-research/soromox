"""Assemble symbolic inertia, passive loads and energies at mass sites."""

import numpy as np

from ....mechanics import layout, traversal
from ....mechanics.constitutive_laws import ellipse_shear_factor, rectangular_shear_area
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
    impedance = dynamics_layout.coordinate_impedance
    preload = impedance.preload.astype(object)
    passive_force = -preload
    damping = np.zeros_like(v)
    for (i, j), (stiffness, viscosity) in zip(
        impedance.pairs, impedance.coefficients, strict=True
    ):
        loss = viscosity * v[j]
        passive_force[i] += stiffness * q[j] + loss
        damping[i] += loss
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
    velocity: np.ndarray,
    damping_force: np.ndarray | None = None,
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
        velocity: Velocity input including the implicit correction when applicable.
        damping_force: Optional separate viscous effort for energy and matrix queries.

    Returns:
        Center pose, mass and central inertia in local axes.
    """
    shape, field, length, fraction, weight, n, left, t, m, index, u, hi, wi = site[
        : layout.INNER_Z + 1
    ]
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

        count = int(m)
        prescribed = bool(site[layout.PRESCRIBED])
        base = field + 1 + (72 if prescribed else 3) * count
        angle, h = [sample(base + j * n, left, t) for j in range(2)]
        w = h if shape == layout.CIRCLE else sample(base + 2 * n, left, t)
        scale, divisor = (1, 12) if shape == layout.RECTANGLE else (np.pi, 4)
        area = (h * w - hi * wi) * scale
        iy = (h * w**3 - hi * wi**3) * scale / divisor
        iz = (w * h**3 - wi * hi**3) * scale / divisor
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
        rate = basis @ velocity[cell]
        if prescribed:
            start = field + 1 + 36 * int(index)
            operators = []
            for offset in (start, start + 36 * count):
                matrix = packed_params[offset : offset + 36]
                if u:
                    matrix = (
                        matrix + (packed_params[offset + 36 : offset + 72] - matrix) * u
                    )
                operators.append(matrix.reshape(6, 6))
            stress = operators[0] @ strain
            loss = operators[1] @ rate
        else:
            young, second, viscosity = [
                sample(field + 1 + j * count, index, u) for j in range(3)
            ]
            if site[layout.SHEAR_MODULUS_INPUT]:
                shear, nu = second, young / (2 * second) - 1
            else:
                shear, nu = young / (2 * (1 + second)), second
            if site[layout.TORSION] > 0:
                torsion = site[layout.TORSION]
            elif site[layout.TORSION] < 0:
                torsion = iy + iz
            elif shape == layout.RECTANGLE:
                thickness = 0.5 * (h - hi if hi else h - positive(h - w))
                perimeter = 2 * (h + w - 2 * thickness)
                torsion = (
                    4 * ((h - thickness) * (w - thickness)) ** 2 * thickness / perimeter
                    + perimeter * thickness**3 / 3
                )
            else:
                torsion = 4 * iy * iz / (iy + iz)
            if site[layout.SHEAR_Y]:
                sy, sz = area * site[layout.SHEAR_Y], area * site[layout.SHEAR_Z]
            elif shape == layout.CIRCLE:
                ratio = (hi / h) ** 2
                term = (1 + ratio) ** 2
                sy = sz = (
                    area
                    * 6
                    * (1 + nu)
                    * term
                    / ((7 + 6 * nu) * term + (20 + 12 * nu) * ratio)
                )
            elif shape == layout.RECTANGLE:
                sy = rectangular_shear_area(h, w, hi, wi)
                sz = rectangular_shear_area(w, h, wi, hi)
            elif hi:
                sy = (
                    area
                    * (1 + nu)
                    / (site[layout.COMPLIANCE_Y] + nu * site[layout.SLOPE_Y])
                )
                sz = (
                    area
                    * (1 + nu)
                    / (site[layout.COMPLIANCE_Z] + nu * site[layout.SLOPE_Z])
                )
            else:
                sy = area * ellipse_shear_factor(h, w, nu)
                sz = area * ellipse_shear_factor(w, h, nu)
            angular = axes @ np.diag([shear * torsion, young * iy, young * iz]) @ axes.T
            linear = axes @ np.diag([young * area, shear * sy, shear * sz]) @ axes.T
            stress = np.r_[angular @ strain[:3], linear @ strain[3:]]
            loss = (
                np.r_[
                    axes @ np.diag([torsion, 3 * iy, 3 * iz]) @ axes.T @ rate[:3],
                    axes @ np.diag([3 * area, sy, sz]) @ axes.T @ rate[3:],
                ]
                * viscosity
            )
        passive_force[cell] += basis.T @ (stress + loss) * ds
        if damping_force is not None:
            damping_force[cell] += basis.T @ loss * ds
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
            motion_traversal,
            packed_params,
            aligned_q,
            node,
            pose,
            site,
            passive_force,
            v,
            damping,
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
