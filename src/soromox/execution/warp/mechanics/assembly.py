# ruff: noqa: UP018
"""Joint, material and attached inertia projection for open trees."""

import warp as wp

from ...mechanics import layout, traversal
from ..math.lie_algebra import se3, so3
from ..math.spatial import Vec6d, angular_part, linear_part
from .kinematics import Path, point_column
from .strain_basis import strain_basis_column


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
        passive_dt: Step duration for implicit passive loads, or zero.
        step_width: Local column capacity for recursive step corrections.
        step_ranges: First coordinate, exclusive end and storage offset per
            dense CUDA site, when integrating passive forces implicitly.
        step_entries: Packed lower triangles of the site corrections by world.
        compute_stiffness: Whether to assemble elastic stiffness terms.
        sites: Quadrature and mass site descriptors in traversal order.
        joints: Velocity indices and packed field offsets by joint axis.
        impedance: Preload, stiffness and damping coefficients.
        terms: Writable mechanical results, one row per world.
        recursive: Whether to use spatial force recursion.
        supports_planar_inertia: Whether planar projection preserves the complete system inertia.
        planar_link_offsets: Link parameter blocks subject to planar strain checks.
        masses: Site inertias indexed by world and site.
        rigid_group_sizes: Number of quadrature sites at the first site of each
            rigid link, -1 at absorbed sites and 0 at independent sites.
        cached_physical_params: Packed physical inputs used to compute each
            world's rigid link inertias. Excludes state and control.
        has_cached_params: Whether each world has initialized its parameter row.
        accelerations: Spatial acceleration scratch by world and node.
        reactions: Reaction wrenches accumulated toward the root.
    """

    rest_energy: wp.float64
    passive_dt: wp.float64
    step_width: int
    step_ranges: wp.array[wp.vec3i]
    step_entries: wp.array2d[wp.float64]
    compute_stiffness: bool
    sites: wp.array2d[wp.float64]
    joints: wp.array2d[int]
    impedance: wp.array2d[wp.float64]
    terms: wp.array2d[wp.float64]
    recursive: bool
    supports_planar_inertia: bool
    planar_link_offsets: wp.array[int]
    masses: wp.array2d[Mass]
    rigid_group_sizes: wp.array[int]
    cached_physical_params: wp.array2d[wp.float64]
    has_cached_params: wp.array[int]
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
        True when scalar joint axes have unit length and planar reference
        strains contain only z curvature and x and y translational strain.
        Initialize the joint contributions in the selected world row of data.terms.
    """
    valid = bool(True)
    for i in range(data.planar_link_offsets.shape[0]):
        index = data.planar_link_offsets[i]
        if (
            params[world, index + 1] != wp.float64(0.0)
            or params[world, index + 2] != wp.float64(0.0)
            or params[world, index + 6] != wp.float64(0.0)
        ):
            valid = False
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
        h = data.passive_dt
        if h > wp.float64(0.0):
            stiffness = params[world, field + layout.STIFFNESS]
            damping = params[world, field + layout.DAMPING]
            effort += h * stiffness * params[world, offset + num_dofs + index]
            data.terms[world, slot] += h * (damping + h * stiffness)
            for k in range(num_dofs):
                stiffness = data.impedance[index, 1 + k]
                damping = data.impedance[index, 1 + num_dofs + k]
                effort += h * stiffness * params[world, offset + num_dofs + k]
                if not data.recursive:
                    data.terms[world, index * num_dofs + k] += h * (
                        damping + h * stiffness
                    )
                elif k == index:
                    data.terms[world, slot] += h * (damping + h * stiffness)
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
    if data.rigid_group_sizes[site] != 0:
        return out, Vec6d(), wp.float64(0.0)
    node = path.targets[site]
    first = int(path.steps[node, traversal.START])
    stop = int(path.steps[node, traversal.STOP])
    fraction = data.sites[site, layout.FRACTION]
    h = data.passive_dt
    delta_xi = Vec6d()
    for j in range(first, stop):
        coordinate = params[world, offset + j]
        if h > wp.float64(0.0):
            coordinate += h * params[world, offset + num_dofs + j]
        delta_xi += (
            strain_basis_column(
                path.steps,
                path.strain_basis,
                world,
                params[world, int(path.steps[node, traversal.FIELD])],
                node,
                j,
                fraction,
                traversal.END,
            )
            * coordinate
        )
    shear = young / (two * (one + nu))
    angular_modulus = (
        rotation
        * wp.diag(wp.vec3d(shear * torsion, young * iy, young * iz))
        * wp.transpose(rotation)
    )
    transverse = shear * wp.float64(5.0) / wp.float64(6.0)
    linear_modulus = wp.diag(wp.vec3d(young, transverse, transverse)) * area
    if data.compute_stiffness or h > wp.float64(0.0):
        # The constitutive law is linear in the active strain coefficients.
        # Contract only the basis columns belonging to this material cell.
        for j in range(first, stop):
            row_basis = strain_basis_column(
                path.steps,
                path.strain_basis,
                world,
                params[world, int(path.steps[node, traversal.FIELD])],
                node,
                j,
                fraction,
                traversal.END,
            )
            column_moment = angular_modulus * angular_part(row_basis)
            force = linear_modulus * linear_part(row_basis)
            end = stop
            if data.recursive or data.step_ranges.shape[0] > 0:
                end = j + 1
            for k in range(first, end):
                column_basis = strain_basis_column(
                    path.steps,
                    path.strain_basis,
                    world,
                    params[world, int(path.steps[node, traversal.FIELD])],
                    node,
                    k,
                    fraction,
                    traversal.END,
                )
                stiffness_entry = ds * (
                    wp.dot(angular_part(column_basis), column_moment)
                    + wp.dot(linear_part(column_basis), force)
                )
                if data.compute_stiffness:
                    data.terms[world, j * num_dofs + k] += stiffness_entry
                elif data.recursive:
                    # Store lower diagonals relative to the row. A block may
                    # include several sites with different starting indices.
                    slot = 2 * num_dofs + j * data.step_width + j - k
                    data.terms[world, slot] += h * h * stiffness_entry
                elif data.step_ranges.shape[0] > 0:
                    # CUDA projects sites concurrently. Give each a private
                    # triangle so assembly can reduce them in quadrature order.
                    row = j - first
                    slot = data.step_ranges[site][2] + row * (row + 1) // 2 + k - first
                    data.step_entries[slot, world] = h * h * stiffness_entry
                else:
                    data.terms[world, j * num_dofs + k] += h * h * stiffness_entry
        if data.compute_stiffness:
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
    first = int(path.steps[node, traversal.START])
    stop = int(path.steps[node, traversal.STOP])
    fraction = data.sites[site, layout.FRACTION]
    row = num_dofs * num_dofs + 2 * num_dofs
    if data.recursive:
        row = 0
    for j in range(first, stop):
        column = strain_basis_column(
            path.steps,
            path.strain_basis,
            world,
            params[world, int(path.steps[node, traversal.FIELD])],
            node,
            j,
            fraction,
            traversal.END,
        )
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
    tensor = wp.mat33d()
    if data.supports_planar_inertia:
        tensor[2, 2] = body.inertia_com[2, 2]
    else:
        tensor = motion.rotation * body.inertia_com * wp.transpose(motion.rotation)
    moment = wp.vec3d()
    acceleration = wp.vec3d()
    if compute_coriolis:
        omega = angular_part(motion.velocity)
        velocity = linear_part(point_column(motion.velocity, position))
        acceleration = linear_part(
            point_column(motion.bias_acceleration, position)
        ) + wp.cross(omega, velocity)
        moment = tensor * angular_part(motion.bias_acceleration) + wp.cross(
            omega, tensor * omega
        )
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
    coriolis_offset = num_dofs * num_dofs
    for a in range(num_dofs):
        first = point_column(path.columns[world, node, a], position)
        linear = linear_part(first)
        angular = angular_part(first)
        if compute_gravity:
            data.terms[world, coriolis_offset + num_dofs + a] -= body.mass * wp.dot(
                linear, gravity
            )
        if compute_coriolis:
            data.terms[world, coriolis_offset + a] += body.mass * wp.dot(
                linear, acceleration
            ) + wp.dot(angular, moment)
        if compute_inertia:
            for b in range(a + 1):
                second = point_column(path.columns[world, node, b], position)
                value = body.mass * wp.dot(linear, linear_part(second))
                if data.supports_planar_inertia:
                    value += first[2] * tensor[2, 2] * second[2]
                else:
                    value += wp.dot(angular, tensor * angular_part(second))
                data.terms[world, a * num_dofs + b] += value
                if b != a:
                    data.terms[world, b * num_dofs + a] += value


@wp.func
def update_cached_params(
    dynamics: Dynamics, packed_params: wp.array2d[wp.float64], local_world_id: int
) -> bool:
    """Update the physical inputs used to cache rigid link inertias.

    Args:
        dynamics: Mass site layout and cache for this model group.
        packed_params: Rows of physical fields followed by state and input.
        local_world_id: World row within this model group.

    Returns:
        True on first use or after a physical parameter edit, including an
        in-place device edit. False if this model has no rigid groups.
    """
    if dynamics.has_cached_params.shape[0] == 0:
        return False
    compute_rigid_inertia = dynamics.has_cached_params[local_world_id] == 0
    for field_index in range(dynamics.cached_physical_params.shape[1]):
        value = packed_params[local_world_id, field_index]
        if (
            compute_rigid_inertia
            or dynamics.cached_physical_params[local_world_id, field_index] != value
        ):
            compute_rigid_inertia = True
            dynamics.cached_physical_params[local_world_id, field_index] = value
    dynamics.has_cached_params[local_world_id] = 1
    return compute_rigid_inertia


@wp.func
def eval_site_mass_properties(
    dynamics: Dynamics,
    path: Path,
    packed_params: wp.array2d[wp.float64],
    local_world_id: int,
    configuration_offset: int,
    num_dofs: int,
    site_index: int,
    compute_rigid_inertia: bool,
) -> Mass:
    """Evaluate one independent site or the combined inertia of a rigid link.

    Args:
        dynamics: Mass site layout, elastic effort buffers and cached inertias.
        path: Motion nodes and local basis indices.
        packed_params: Rows of physical fields followed by state and input.
        local_world_id: World row within this model group.
        configuration_offset: First reduced configuration column in the packed row.
        num_dofs: Number of generalized velocities.
        site_index: Independent mass site or first site of a rigid group.
        compute_rigid_inertia: Recompute rigid link inertia after a parameter change.

    Returns:
        Mass in kilograms, local center in meters and central inertia in kg m².
        A rigid link stores its combined properties at the first site in the
        link base frame. A negative mass indicates invalid input.
    """
    num_sites = dynamics.rigid_group_sizes[site_index]
    if num_sites == 0:
        return accumulate_site_terms(
            dynamics,
            path,
            packed_params,
            local_world_id,
            configuration_offset,
            num_dofs,
            site_index,
        )
    if not compute_rigid_inertia:
        return dynamics.masses[local_world_id, site_index]
    body = Mass()
    length_offset = int(dynamics.sites[site_index, layout.LENGTH])
    xi = Vec6d()
    for i in range(6):
        xi[i] = (
            packed_params[local_world_id, length_offset + 1 + i]
            * packed_params[local_world_id, length_offset]
        )
    eye = wp.diag(wp.vec3d(wp.float64(1.0)))
    for sample_index in range(site_index, site_index + num_sites):
        sample_mass = accumulate_site_terms(
            dynamics,
            path,
            packed_params,
            local_world_id,
            configuration_offset,
            num_dofs,
            sample_index,
        )
        if sample_mass.mass < wp.float64(0.0):
            body.mass = wp.float64(-1.0)
            break
        frame = se3.exp(xi * dynamics.sites[sample_index, layout.FRACTION])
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
    dynamics.masses[local_world_id, site_index] = body
    return body
