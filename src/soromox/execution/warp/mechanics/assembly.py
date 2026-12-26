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
    tensor: wp.mat33d
    passive: Vec6d
    code: int


@wp.func
def rod_section(
    p: wp.array2d[wp.float64],
    i: int,
    active: wp.array[int],
    delta: Vec6d,
    need_passive: bool,
) -> RodSection:
    """Resolve material properties and integrate elastic effort.

    Args:
        p: Packed physical parameters.
        i: World row in this group.
        active: Indices of the active strain components.
        delta: Strain relative to the reference configuration.
        need_passive: Whether to project the elastic effort.

    Returns:
        Linear density, central inertia per meter, elastic effort and status.
    """
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    section = RodSection()
    passive = Vec6d()
    L = p[i, layout.LENGTH]
    rho = p[i, layout.DENSITY]
    h = p[i, layout.HEIGHT]
    w = p[i, layout.WIDTH]
    E = p[i, layout.YOUNG_MODULUS]
    nu = p[i, layout.POISSON_RATIO]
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
    R = so3.exp(wp.vec3d(p[i, layout.ANGLE], 0.0, 0.0))
    local_tensor = R * wp.diag(wp.vec3d(iy + iz, iy, iz) * rho) * wp.transpose(R)
    if need_passive:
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
            * angular_part(delta)
        )
        shear = G * wp.float64(5.0) / wp.float64(6.0)
        linear = wp.diag(wp.vec3d(E, shear, shear)) * linear_part(delta) * area
        restoring = Vec6d(
            angular[0], angular[1], angular[2], linear[0], linear[1], linear[2]
        )
        for j in range(active.shape[0]):
            passive[j] = L * restoring[active[j]]

    section.density = density
    section.tensor = local_tensor
    section.passive = passive
    return section


@wp.func
def joint_terms(
    p: wp.array2d[wp.float64],
    i: int,
    q: Vec6d,
    v: Vec6d,
    coupled: wp.array2d[wp.float64],
    need_passive: bool,
) -> tuple[Terms, int]:
    """Assemble armature inertia and the two revolute joint loads.

    Args:
        p: Packed parameters.
        i: Group row.
        q: Joint angles.
        v: Joint velocities.
        coupled: Joint preload, stiffness and damping matrices.
        need_passive: Whether to evaluate passive loads.

    Returns:
        Initial mechanical terms and a status code for axis validation.
    """
    one = wp.float64(1.0)
    failed = int(0)
    M = Mat6()
    passive = Vec6d()
    for j in range(2):
        start = layout.FIRST_JOINT + j * layout.JOINT_WIDTH
        axis = wp.vec3d(p[i, start], p[i, start + 1], p[i, start + 2])
        if wp.abs(wp.length(axis) - one) > wp.float64(1.0e-5):
            failed = _INVALID_INPUT
        M[j, j] = p[i, start + layout.ARMATURE]
        if need_passive:
            passive[j] = (
                p[i, start + layout.STIFFNESS] * (q[j] - p[i, start + layout.REST])
                + p[i, start + layout.DAMPING] * v[j]
                - coupled[j, 0]
            )
            for k in range(2):
                passive[j] += coupled[j, k + 1] * q[k] + coupled[j, k + 3] * v[k]

    terms = Terms()
    terms.inertia_matrix = M
    terms.passive_force = passive
    return terms, failed


@wp.func
def accumulate_point(
    terms: Terms,
    n: int,
    J: Mat6,
    rate: Vec6d,
    pos: wp.vec3d,
    rot: wp.mat33d,
    mass: wp.float64,
    tensor: wp.mat33d,
    v: Vec6d,
    g: wp.vec3d,
    need_inertia: bool,
    need_coriolis: bool,
    need_gravity: bool,
) -> Terms:
    """Project one mass at its center onto the generalized coordinates.

    Args:
        terms: Contributions accumulated at earlier sites.
        n: Active velocity dimension.
        J: Center of mass Jacobian.
        rate: Convective rate of the spatial velocity at the world origin.
        pos: World position of the center of mass.
        rot: Local to world rotation.
        mass: Body or quadrature mass in kilograms.
        tensor: Central inertia in local axes.
        v: Generalized velocities.
        g: World gravity vector.
        need_inertia: Accumulate the generalized inertia matrix.
        need_coriolis: Accumulate the velocity dependent forces.
        need_gravity: Accumulate gravity compensation.

    Returns:
        Updated mechanical terms with the requested projections.
    """
    M = terms.inertia_matrix
    gravity = terms.gravity_force
    coriolis = terms.coriolis_force
    inertia_world = wp.mat33d()
    moment = wp.vec3d()
    accel = wp.vec3d()
    if need_inertia or need_coriolis:
        inertia_world = rot * tensor * wp.transpose(rot)
    if need_coriolis:
        velocity = J * v
        omega = angular_part(velocity)
        alpha = angular_part(rate)
        accel = (
            linear_part(rate)
            + wp.cross(alpha, pos)
            + wp.cross(omega, linear_part(velocity))
        )
        moment = inertia_world * alpha + wp.cross(omega, inertia_world * omega)
    for a in range(n):
        ca = column(J, a)
        linear_a = linear_part(ca)
        angular_a = angular_part(ca)
        if need_gravity:
            gravity[a] -= mass * wp.dot(linear_a, g)
        if need_coriolis:
            coriolis[a] += mass * wp.dot(linear_a, accel) + wp.dot(angular_a, moment)
        if need_inertia:
            for b in range(n):
                cb = column(J, b)
                M[a, b] += mass * wp.dot(linear_a, linear_part(cb)) + wp.dot(
                    angular_a, inertia_world * angular_part(cb)
                )

    out = Terms()
    out.inertia_matrix = M
    out.coriolis_force = coriolis
    out.gravity_force = gravity
    out.passive_force = terms.passive_force
    return out


@wp.func
def site_inertia(
    p: wp.array2d[wp.float64],
    i: int,
    base: int,
    weight: wp.float64,
    section: RodSection,
    rot: wp.mat33d,
    origin: wp.vec3d,
) -> tuple[wp.float64, wp.mat33d, wp.vec3d]:
    """Resolve the central inertia for a body or distributed quadrature point.

    Args:
        p: Packed physical fields.
        i: Local world row.
        base: Body offset, negative for a distributed point.
        weight: Quadrature weight on the unit interval.
        section: Rod properties per meter.
        rot: Attachment rotation in the world.
        origin: Attachment origin in the world.

    Returns:
        Mass in kilograms, local central inertia and world center of mass.
    """
    if base < 0:
        ds = p[i, layout.LENGTH] * weight
        return section.density * ds, section.tensor * ds, origin
    mass = p[i, base + layout.MASS]
    com = base + layout.COM
    center = origin + rot * wp.vec3d(p[i, com], p[i, com + 1], p[i, com + 2])
    tensor = wp.mat33d()
    for a in range(3):
        for b in range(3):
            tensor[a, b] = p[i, base + layout.INERTIA_COM + a * 3 + b]
    return mass, tensor, center
