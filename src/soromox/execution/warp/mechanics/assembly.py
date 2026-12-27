# ruff: noqa: UP018
"""Joint, material and attached inertia projection for serial models."""

import warp as wp

from ...mechanics import layout
from ...mechanics import serial as s
from ..math.lie_algebra import se3, so3
from ..math.spatial import Vec6d, angular_part, linear_part
from .kinematics import Path, point_column
from .strain import basis_column


@wp.struct
class Mass:
    """Inertial properties at a mass site.

    Attributes:
        mass: Site mass in kilograms.
        com: Center of mass offset in local meters.
        inertia_com: Central inertia tensor in local axes in kg m².
    """

    mass: wp.float64
    com: wp.vec3d
    inertia_com: wp.mat33d


@wp.struct
class Dynamics:
    """Physical fields and output buffers for one group of worlds.

    Attributes:
        rest_energy: Constant elastic energy contribution in joules.
        compute_stiffness: Whether to assemble elastic stiffness terms.
        sites: Quadrature and mass site descriptors in traversal order.
        joints: Velocity indices and packed field offsets by joint axis.
        impedance: Preload, stiffness and damping coefficients.
        terms: Writable mechanical results, one row per world.
        recursive: Whether to use spatial force recursion.
        masses: Site inertias indexed by world and site.
        rigid: Sample count at each aggregate start, -1 inside and zero elsewhere.
        previous: Last physical parameter row for each cached world.
        ready: Per-world flag indicating whether a previous row is available.
        accelerations: Spatial acceleration scratch by world and node.
        reactions: Reaction wrenches accumulated toward the root.
    """

    rest_energy: wp.float64
    compute_stiffness: bool
    sites: wp.array2d[wp.float64]
    joints: wp.array2d[int]
    impedance: wp.array2d[wp.float64]
    terms: wp.array2d[wp.float64]
    recursive: bool
    masses: wp.array2d[Mass]
    rigid: wp.array[int]
    previous: wp.array2d[wp.float64]
    ready: wp.array[int]
    accelerations: wp.array2d[Vec6d]
    reactions: wp.array2d[Vec6d]


@wp.func
def joint_terms(
    data: Dynamics,
    params: wp.array2d[wp.float64],
    world: int,
    offset: int,
    num_dofs: int,
) -> bool:
    """Initialize inertia and passive compensation in velocity order.

    Args:
        data: Model offsets, coupling coefficients and scratch.
        params: Packed physical inputs and state.
        world: Group row.
        offset: Index of the first configuration coordinate.
        num_dofs: Velocity width.

    Returns:
        Whether the scalar joint axes are unit vectors.
    """
    valid = bool(True)
    passive = num_dofs * num_dofs + 2 * num_dofs
    if data.recursive:
        passive = 0
    for j in range(data.terms.shape[1]):
        data.terms[world, j] = wp.float64(0.0)
    for j in range(data.joints.shape[0]):
        index = data.joints[j, 0]
        axis = data.joints[j, 1]
        field = data.joints[j, 2]
        direction = wp.vec3d(
            params[world, axis], params[world, axis + 1], params[world, axis + 2]
        )
        if wp.abs(wp.length(direction) - wp.float64(1.0)) >= wp.float64(1e-5):
            valid = False
        slot = index * num_dofs + index
        if data.recursive:
            slot = num_dofs + index
        data.terms[world, slot] = params[world, field + layout.ARMATURE]
        effort = (
            params[world, field + layout.STIFFNESS]
            * (params[world, offset + index] - params[world, field + layout.REST])
            + params[world, field + layout.DAMPING]
            * params[world, offset + num_dofs + index]
            - data.impedance[index, 0]
        )
        for k in range(2 * num_dofs):
            effort += data.impedance[index, 1 + k] * params[world, offset + k]
        data.terms[world, passive + index] = effort
    return valid


@wp.func
def sample(
    data: Dynamics,
    params: wp.array2d[wp.float64],
    site: int,
    world: int,
    start: int,
    column: int,
) -> wp.float64:
    """Interpolate one packed physical property.

    Args:
        data: Profile metadata.
        params: Physical values.
        site: Quadrature index.
        world: Group row.
        start: Offset of the first value.
        column: Offset of interpolation metadata.

    Returns:
        The property at the quadrature point.
    """
    left = start + int(data.sites[site, column + 1])
    value = params[world, left]
    if int(data.sites[site, column]) > 1:
        value += data.sites[site, column + 2] * (params[world, left + 1] - value)
    return value


@wp.func
def eval_mass_site(
    data: Dynamics,
    path: Path,
    params: wp.array2d[wp.float64],
    world: int,
    offset: int,
    num_dofs: int,
    site: int,
) -> tuple[Mass, Vec6d, wp.float64]:
    """Evaluate central inertia and elastic stress at a mass site.

    Args:
        data: Mass site descriptors and term buffers.
        path: Motion nodes with local basis indices.
        params: Physical parameters and state.
        world: Group row.
        offset: First configuration column.
        num_dofs: Velocity width.
        site: Mass site in quadrature or attachment order.

    Returns:
        Mass properties, stress and integration weight. A negative mass flags
        invalid input. A zero weight skips the passive force projection.
    """
    out = Mass()
    field = int(data.sites[site, layout.FIELD])
    shape = int(data.sites[site, layout.SHAPE])
    if shape == layout.BODY:
        out.mass = params[world, field + layout.MASS]
        for a in range(3):
            out.com[a] = params[world, field + layout.COM + a]
            for b in range(3):
                out.inertia_com[a, b] = params[
                    world, field + layout.INERTIA_COM + a * 3 + b
                ]
        return out, Vec6d(), wp.float64(0.0)

    ds = (
        params[world, int(data.sites[site, layout.LENGTH])]
        * data.sites[site, layout.WEIGHT]
    )
    rho = params[world, field + layout.DENSITY]
    m = int(data.sites[site, layout.MATERIAL_COUNT])
    n = int(data.sites[site, layout.SECTION_COUNT])
    base = field + 1 + 2 * m
    young = sample(data, params, site, world, field + 1, layout.MATERIAL_COUNT)
    nu = sample(data, params, site, world, field + 1 + m, layout.MATERIAL_COUNT)
    angle = sample(data, params, site, world, base, layout.SECTION_COUNT)
    h = sample(data, params, site, world, base + n, layout.SECTION_COUNT)
    w = h
    if shape != layout.CIRCLE:
        w = sample(data, params, site, world, base + 2 * n, layout.SECTION_COUNT)
    hi = data.sites[site, layout.INNER_Y]
    wi = data.sites[site, layout.INNER_Z]
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    two = wp.float64(2.0)
    four = wp.float64(4.0)
    if (
        ds <= zero
        or h <= hi
        or w <= wi
        or rho < zero
        or young <= zero
        or nu <= -one
        or nu >= wp.float64(0.5)
    ):
        out.mass = -one
        return out, Vec6d(), wp.float64(0.0)
    area = h * w
    moment = area / wp.float64(12.0)
    torsion = wp.float64(0.0)
    if shape == layout.RECTANGLE:
        t = wp.min(h, w) * wp.float64(0.5)
        perimeter = two * (h + w - two * t)
        mid = (h - t) * (w - t)
        torsion = four * mid * mid * t / perimeter + perimeter * t * t * t / wp.float64(
            3.0
        )
    else:
        area = area * wp.float64(3.141592653589793)
        moment = area / four
        torsion = area * h * h * w * w / (h * h + w * w)
    iy = moment * w * w
    iz = moment * h * h
    if hi > zero:
        cavity = hi * wi
        factor = cavity / wp.float64(12.0)
        if shape == layout.RECTANGLE:
            t_inner = wp.min(hi, wi) * wp.float64(0.5)
            perimeter_inner = two * (hi + wi - two * t_inner)
            middle = (hi - t_inner) * (wi - t_inner)
            torsion -= (
                four * middle * middle * t_inner / perimeter_inner
                + perimeter_inner * t_inner * t_inner * t_inner / wp.float64(3.0)
            )
        else:
            cavity *= wp.float64(3.141592653589793)
            factor = cavity / four
            torsion -= cavity * hi * hi * wi * wi / (hi * hi + wi * wi)
        area -= cavity
        iy -= factor * wi * wi
        iz -= factor * hi * hi
    rotation = so3.exp(wp.vec3d(angle, zero, zero))
    out.mass = rho * area * ds
    out.inertia_com = (
        rotation
        * wp.diag(wp.vec3d(iy + iz, iy, iz) * (rho * ds))
        * wp.transpose(rotation)
    )
    if data.rigid[site] != 0:
        return out, Vec6d(), wp.float64(0.0)
    node = path.targets[site]
    first = int(path.steps[node, s.START])
    stop = int(path.steps[node, s.STOP])
    fraction = data.sites[site, layout.FRACTION]
    delta_xi = Vec6d()
    for j in range(first, stop):
        delta_xi += (
            basis_column(path.steps, path.components, node, j, fraction)
            * params[world, offset + j]
        )
    shear = young / (two * (one + nu))
    angular_modulus = (
        rotation
        * wp.diag(wp.vec3d(shear * torsion, young * iy, young * iz))
        * wp.transpose(rotation)
    )
    transverse = shear * wp.float64(5.0) / wp.float64(6.0)
    linear_modulus = wp.diag(wp.vec3d(young, transverse, transverse)) * area
    if data.compute_stiffness:
        # The constitutive law is linear in the active strain coefficients.
        # Contract only the basis columns belonging to this material cell.
        for j in range(first, stop):
            row_basis = basis_column(path.steps, path.components, node, j, fraction)
            column_moment = angular_modulus * angular_part(row_basis)
            force = linear_modulus * linear_part(row_basis)
            for k in range(first, stop):
                column_basis = basis_column(
                    path.steps, path.components, node, k, fraction
                )
                data.terms[world, j * num_dofs + k] += ds * (
                    wp.dot(angular_part(column_basis), column_moment)
                    + wp.dot(linear_part(column_basis), force)
                )
        return out, Vec6d(), wp.float64(0.0)
    bending = angular_modulus * angular_part(delta_xi)
    tension = linear_modulus * linear_part(delta_xi)
    stress = Vec6d(
        bending[0], bending[1], bending[2], tension[0], tension[1], tension[2]
    )
    return out, stress, ds


@wp.func
def accumulate_site_terms(
    data: Dynamics,
    path: Path,
    params: wp.array2d[wp.float64],
    world: int,
    offset: int,
    num_dofs: int,
    site: int,
) -> Mass:
    """Return the mass properties and add elastic effort at one mass site.

    A site is either a rod quadrature point or an attached rigid body.
    Only the quadrature point contributes elastic stress.

    Args:
        data: Mass site descriptors and term buffers.
        path: Motion nodes with local basis indices.
        params: Physical parameters and state.
        world: Group row.
        offset: First configuration column.
        num_dofs: Velocity width.
        site: Mass site in quadrature or attachment order.

    Returns:
        Central mass properties with negative mass marking invalid input.
    """
    out, stress, ds = eval_mass_site(data, path, params, world, offset, num_dofs, site)
    if ds == wp.float64(0.0):
        return out
    node = path.targets[site]
    first = int(path.steps[node, s.START])
    stop = int(path.steps[node, s.STOP])
    fraction = data.sites[site, layout.FRACTION]
    row = num_dofs * num_dofs + 2 * num_dofs
    if data.recursive:
        row = 0
    for j in range(first, stop):
        column = basis_column(path.steps, path.components, node, j, fraction)
        data.terms[world, row + j] += ds * wp.dot(column, stress)
    return out


@wp.func
def point_dynamics(
    data: Dynamics,
    path: Path,
    world: int,
    node: int,
    body: Mass,
    compute_coriolis: bool,
) -> tuple[wp.vec3d, wp.mat33d, wp.vec3d, wp.vec3d]:
    """Express a mass site's inertia and convective loads in world axes.

    Args:
        data: Mechanical layout and inertia settings.
        path: Motion at each attachment.
        world: Group row.
        node: Motion index for the site.
        body: Mass and inertia in the attached frame.
        compute_coriolis: Include convective loads.

    Returns:
        Center position, inertia about the center, acceleration and moment.
    """
    motion = path.poses[world, node]
    position = motion.position + motion.rotation * body.com
    tensor = motion.rotation * body.inertia_com * wp.transpose(motion.rotation)
    moment = wp.vec3d()
    acceleration = wp.vec3d()
    if compute_coriolis:
        omega = angular_part(motion.velocity)
        velocity = linear_part(point_column(motion.velocity, position))
        acceleration = linear_part(point_column(motion.bias, position)) + wp.cross(
            omega, velocity
        )
        moment = tensor * angular_part(motion.bias) + wp.cross(omega, tensor * omega)
    return position, tensor, acceleration, moment


@wp.func
def accumulate_point_inertia(
    data: Dynamics,
    path: Path,
    world: int,
    num_dofs: int,
    node: int,
    body: Mass,
    gravity: wp.vec3d,
    compute_inertia: bool,
    compute_coriolis: bool,
    compute_gravity: bool,
) -> None:
    """Project one center of mass into generalized coordinates.

    Args:
        data: Output term buffers.
        path: Poses, spatial velocities and Jacobian columns.
        world: Group row.
        num_dofs: Velocity width.
        node: Motion index.
        body: Local mass properties.
        gravity: World gravitational acceleration.
        compute_inertia: Accumulate the symmetric matrix.
        compute_coriolis: Project the convective acceleration.
        compute_gravity: Project the gravity compensation.

    Returns:
        None. Add the requested contributions in place.
    """
    position, tensor, acceleration, moment = point_dynamics(
        data, path, world, node, body, compute_coriolis
    )
    bias = num_dofs * num_dofs
    for a in range(num_dofs):
        first = point_column(path.columns[world, node, a], position)
        linear = linear_part(first)
        angular = angular_part(first)
        if compute_gravity:
            data.terms[world, bias + num_dofs + a] -= body.mass * wp.dot(
                linear, gravity
            )
        if compute_coriolis:
            data.terms[world, bias + a] += body.mass * wp.dot(
                linear, acceleration
            ) + wp.dot(angular, moment)
        if compute_inertia:
            for b in range(a + 1):
                second = point_column(path.columns[world, node, b], position)
                value = body.mass * wp.dot(linear, linear_part(second)) + wp.dot(
                    angular, tensor * angular_part(second)
                )
                data.terms[world, a * num_dofs + b] += value
                if b != a:
                    data.terms[world, b * num_dofs + a] += value


@wp.func
def refresh(data: Dynamics, params: wp.array2d[wp.float64], world: int) -> bool:
    """Check physical values before reuse, including direct device edits.

    Args:
        data: Workspace cache.
        params: Packed device operands.
        world: Model group row.

    Returns:
        Whether any rigid aggregate needs recomputation.
    """
    if data.ready.shape[0] == 0:
        return False
    changed = data.ready[world] == 0
    for j in range(data.previous.shape[1]):
        current = params[world, j]
        if changed or data.previous[world, j] != current:
            changed = True
            data.previous[world, j] = current
    data.ready[world] = 1
    return changed


@wp.func
def mass_at(
    data: Dynamics,
    path: Path,
    params: wp.array2d[wp.float64],
    world: int,
    offset: int,
    num_dofs: int,
    site: int,
    changed: bool,
) -> Mass:
    """Reduce all the fixed shape samples to one inertia in the link base.

    Args:
        data: Physical metadata and mass cache.
        path: Kinematic workspace.
        params: Packed device operands.
        world: Model group row.
        offset: Configuration column.
        num_dofs: Velocity width.
        site: First quadrature index.
        changed: Refresh the cached inertia for this world.

    Returns:
        Mass in kilograms, local center in meters and central inertia in
        kg m². For a rigid group the first site stores the aggregate.
    """
    count = data.rigid[site]
    if count == 0:
        return accumulate_site_terms(data, path, params, world, offset, num_dofs, site)
    if not changed:
        return data.masses[world, site]
    body = Mass()
    field = int(data.sites[site, layout.LENGTH])
    xi = Vec6d()
    for i in range(6):
        xi[i] = params[world, field + 1 + i] * params[world, field]
    eye = wp.diag(wp.vec3d(wp.float64(1.0)))
    for j in range(site, site + count):
        sample_mass = accumulate_site_terms(
            data, path, params, world, offset, num_dofs, j
        )
        if sample_mass.mass < wp.float64(0.0):
            body.mass = wp.float64(-1.0)
            break
        frame = se3.exp(xi * data.sites[j, layout.FRACTION])
        rotation = se3.rotation(frame)
        point = wp.vec3d(frame[0, 3], frame[1, 3], frame[2, 3])
        body.mass += sample_mass.mass
        body.com += point * sample_mass.mass
        body.inertia_com += (
            rotation * sample_mass.inertia_com * wp.transpose(rotation)
            + (eye * wp.dot(point, point) - wp.outer(point, point)) * sample_mass.mass
        )
    if body.mass > wp.float64(0.0):
        body.com = body.com / body.mass
        body.inertia_com -= (
            eye * wp.dot(body.com, body.com) - wp.outer(body.com, body.com)
        ) * body.mass
    data.masses[world, site] = body
    return body
