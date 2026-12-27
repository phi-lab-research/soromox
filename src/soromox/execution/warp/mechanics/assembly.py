# ruff: noqa: UP018
"""Device operations for passive forces and generalized inertia projection."""

import warp as wp

from ...mechanics import layout
from ...status import StatusCode
from ..math.lie_algebra import so3
from ..math.spatial import Mat6, Vec6d, angular_part, column, linear_part

_INVALID_INPUT = wp.constant(int(StatusCode.INVALID_INPUT))


@wp.struct
class Terms:
    """Accumulate one world's terms locally, padded to six coordinates."""

    inertia_matrix: Mat6
    coriolis_force: Vec6d
    gravity_force: Vec6d
    passive_force: Vec6d


@wp.struct
class RodSection:
    """Distributed inertia and passive effort of the rectangular rod."""

    density: wp.float64
    inertia_com: wp.mat33d
    passive: Vec6d
    code: int


@wp.func
def rod_section(
    packed_params: wp.array2d[wp.float64],
    local_world_id: int,
    strain_indices: wp.array[int],
    delta_xi: Vec6d,
    compute_passive: bool,
) -> RodSection:
    """Resolve material properties and integrate elastic effort.

    Args:
        packed_params: Packed physical parameters.
        local_world_id: World row in this group.
        strain_indices: Indices of the active strain components.
        delta_xi: Strain relative to the reference configuration.
        compute_passive: Whether to project the elastic effort.

    Returns:
        Linear density, central inertia per meter, elastic effort and status.
    """
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    section = RodSection()
    passive = Vec6d()
    L = packed_params[local_world_id, layout.LENGTH]
    rho = packed_params[local_world_id, layout.DENSITY]
    h = packed_params[local_world_id, layout.CROSS_SECTION_HEIGHT]
    w = packed_params[local_world_id, layout.CROSS_SECTION_WIDTH]
    E = packed_params[local_world_id, layout.YOUNG_MODULUS]
    nu = packed_params[local_world_id, layout.POISSON_RATIO]
    if (
        rho < zero
        or h <= zero
        or w <= zero
        or zero >= E
        or nu <= -one
        or nu >= wp.float64(0.5)
    ):
        section.code = _INVALID_INPUT
    area = h * w
    density = rho * area
    iy = area * w * w / wp.float64(12.0)
    iz = area * h * h / wp.float64(12.0)
    R = so3.exp(
        wp.vec3d(packed_params[local_world_id, layout.CROSS_SECTION_ANGLE], 0.0, 0.0)
    )
    local_tensor = R * wp.diag(wp.vec3d(iy + iz, iy, iz) * rho) * wp.transpose(R)
    if compute_passive:
        t = wp.min(h, w) * wp.float64(0.5)
        perimeter = wp.float64(2.0) * (h + w - wp.float64(2.0) * t)
        mid = (h - t) * (w - t)
        torsion = wp.float64(
            4.0
        ) * mid * mid * t / perimeter + perimeter * t * t * t / wp.float64(3.0)
        G = E / (wp.float64(2.0) * (one + nu))
        angular = (
            R
            * wp.diag(wp.vec3d(G * torsion, E * iy, E * iz))
            * wp.transpose(R)
            * angular_part(delta_xi)
        )
        shear = G * wp.float64(5.0) / wp.float64(6.0)
        linear = wp.diag(wp.vec3d(E, shear, shear)) * linear_part(delta_xi) * area
        restoring = Vec6d(
            angular[0], angular[1], angular[2], linear[0], linear[1], linear[2]
        )
        for j in range(strain_indices.shape[0]):
            passive[j] = L * restoring[strain_indices[j]]

    section.density = density
    section.inertia_com = local_tensor
    section.passive = passive
    return section


@wp.func
def joint_terms(
    packed_params: wp.array2d[wp.float64],
    local_world_id: int,
    q: Vec6d,
    v: Vec6d,
    joint_coupling: wp.array2d[wp.float64],
    compute_passive: bool,
) -> tuple[Terms, int]:
    """Assemble armature inertia and the two revolute joint loads.

    Args:
        packed_params: Packed parameters.
        local_world_id: Group row.
        q: Joint angles.
        v: Joint velocities.
        joint_coupling: Joint preload, stiffness and damping matrices.
        compute_passive: Whether to evaluate passive loads.

    Returns:
        Initial mechanical terms and a status code for axis validation.
    """
    one = wp.float64(1.0)
    failed = int(0)
    M = Mat6()
    passive = Vec6d()
    for j in range(2):
        start = layout.FIRST_JOINT + j * layout.JOINT_WIDTH
        axis = wp.vec3d(
            packed_params[local_world_id, start],
            packed_params[local_world_id, start + 1],
            packed_params[local_world_id, start + 2],
        )
        if wp.abs(wp.length(axis) - one) > wp.float64(1.0e-5):
            failed = _INVALID_INPUT
        M[j, j] = packed_params[local_world_id, start + layout.ARMATURE]
        if compute_passive:
            passive[j] = (
                packed_params[local_world_id, start + layout.STIFFNESS]
                * (q[j] - packed_params[local_world_id, start + layout.REST])
                + packed_params[local_world_id, start + layout.DAMPING] * v[j]
                - joint_coupling[j, 0]
            )
            for k in range(2):
                passive[j] += (
                    joint_coupling[j, k + 1] * q[k] + joint_coupling[j, k + 3] * v[k]
                )

    terms = Terms()
    terms.inertia_matrix = M
    terms.passive_force = passive
    return terms, failed


@wp.func
def accumulate_point_inertia(
    terms: Terms,
    num_dofs: int,
    jacobian: Mat6,
    convective_acceleration: Vec6d,
    position: wp.vec3d,
    rotation: wp.mat33d,
    mass: wp.float64,
    inertia_com: wp.mat33d,
    v: Vec6d,
    gravity: wp.vec3d,
    compute_inertia: bool,
    compute_coriolis: bool,
    compute_gravity: bool,
) -> Terms:
    """Project one mass at its center onto the generalized coordinates.

    Args:
        terms: Contributions accumulated at earlier sites.
        num_dofs: Active velocity dimension.
        jacobian: Center of mass Jacobian.
        convective_acceleration: Convective rate of the spatial velocity at the world origin.
        position: World position of the center of mass.
        rotation: Local to world rotation.
        mass: Body or quadrature mass in kilograms.
        inertia_com: Central inertia in local axes.
        v: Generalized velocities.
        gravity: World gravity vector.
        compute_inertia: Accumulate the generalized inertia matrix.
        compute_coriolis: Accumulate the velocity dependent forces.
        compute_gravity: Accumulate gravity compensation.

    Returns:
        Updated mechanical terms with the requested projections.
    """
    M = terms.inertia_matrix
    gravity_force = terms.gravity_force
    coriolis = terms.coriolis_force
    inertia_world = wp.mat33d()
    moment = wp.vec3d()
    accel = wp.vec3d()
    if compute_inertia or compute_coriolis:
        inertia_world = rotation * inertia_com * wp.transpose(rotation)
    if compute_coriolis:
        velocity = jacobian * v
        omega = angular_part(velocity)
        alpha = angular_part(convective_acceleration)
        accel = (
            linear_part(convective_acceleration)
            + wp.cross(alpha, position)
            + wp.cross(omega, linear_part(velocity))
        )
        moment = inertia_world * alpha + wp.cross(omega, inertia_world * omega)
    for a in range(num_dofs):
        ca = column(jacobian, a)
        linear_a = linear_part(ca)
        angular_a = angular_part(ca)
        if compute_gravity:
            gravity_force[a] -= mass * wp.dot(linear_a, gravity)
        if compute_coriolis:
            coriolis[a] += mass * wp.dot(linear_a, accel) + wp.dot(angular_a, moment)
        if compute_inertia:
            for b in range(num_dofs):
                cb = column(jacobian, b)
                M[a, b] += mass * wp.dot(linear_a, linear_part(cb)) + wp.dot(
                    angular_a, inertia_world * angular_part(cb)
                )

    out = Terms()
    out.inertia_matrix = M
    out.coriolis_force = coriolis
    out.gravity_force = gravity_force
    out.passive_force = terms.passive_force
    return out


@wp.func
def site_inertia(
    packed_params: wp.array2d[wp.float64],
    local_world_id: int,
    base: int,
    weight: wp.float64,
    section: RodSection,
    rotation: wp.mat33d,
    origin: wp.vec3d,
) -> tuple[wp.float64, wp.mat33d, wp.vec3d]:
    """Resolve the central inertia for a body or distributed quadrature point.

    Args:
        packed_params: Packed physical fields.
        local_world_id: Local world row.
        base: Body offset, negative for a distributed point.
        weight: Quadrature weight on the unit interval.
        section: Rod properties per meter.
        rotation: Attachment rotation in the world.
        origin: Attachment origin in the world.

    Returns:
        Mass in kilograms, local central inertia and world center of mass.
    """
    if base < 0:
        ds = packed_params[local_world_id, layout.LENGTH] * weight
        return section.density * ds, section.inertia_com * ds, origin
    mass = packed_params[local_world_id, base + layout.MASS]
    com = base + layout.COM
    center = origin + rotation * wp.vec3d(
        packed_params[local_world_id, com],
        packed_params[local_world_id, com + 1],
        packed_params[local_world_id, com + 2],
    )
    inertia_com = wp.mat33d()
    for a in range(3):
        for b in range(3):
            inertia_com[a, b] = packed_params[
                local_world_id, base + layout.INERTIA_COM + a * 3 + b
            ]
    return mass, inertia_com, center
