# ruff: noqa: UP018
"""Joint, material and attached inertia projection for open trees."""

import warp as wp

from ...mechanics import layout, traversal
from ..math.lie_algebra import se3, so3
from ..math.spatial import Vec6d, angular_part, linear_part
from .kinematics import MotionWorkspace, point_column
from .strain_basis import strain_basis_column


@wp.struct
class MassProperties:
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
class DynamicsWorkspace:
    """Physical fields and output buffers for one group of worlds.

    Attributes:
        elastic_energy_offset: Constant elastic energy contribution in joules.
        dt: Step duration for implicit passive loads, or zero.
        max_block_dofs: Local column capacity for recursive step corrections.
        site_stiffness_ranges: First coordinate, exclusive end and storage offset per
            CUDA site for material force and implicit stiffness projection.
        site_inertia_corrections: Packed lower triangles of the site corrections by world.
        projected_configuration: Configuration saved by velocity projection, empty outside a bilateral rollout.
        projected_matrix: Physical dense inertia including armature, before factorization.
        reuse_inertia: Whether each world has a matching projected configuration.
        projection_motion_codes: Validity of the final CPU projection traversal, empty for a fresh evaluation.
        inertia_only: Factor physical inertia without computing free acceleration.
        compute_stiffness: Whether to assemble elastic stiffness terms.
        mass_sites: Quadrature and mass site descriptors in traversal order.
        active_site_indices: Map from projected rows to physical mass sites.
            Empty when both orders agree.
        scalar_joint_offsets: Velocity index, axis offset and passive field offset per scalar joint.
        impedance_entries: Nonzero stiffness or damping pairs in row-major order.
        impedance_coefficients: Stiffness and damping for each nonzero pair.
        impedance_preload: Spring preload in generalized velocity order.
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

    elastic_energy_offset: wp.float64
    dt: wp.float64
    max_block_dofs: int
    site_stiffness_ranges: wp.array[wp.vec3i]
    site_inertia_corrections: wp.array2d[wp.float64]
    projected_configuration: wp.array2d[wp.float64]
    projected_matrix: wp.array2d[wp.float64]
    reuse_inertia: wp.array[int]
    projection_motion_codes: wp.array[int]
    inertia_only: bool
    compute_stiffness: bool
    mass_sites: wp.array2d[wp.float64]
    active_site_indices: wp.array[int]
    scalar_joint_offsets: wp.array2d[int]
    impedance_entries: wp.array[wp.vec2i]
    impedance_coefficients: wp.array[wp.vec2d]
    impedance_preload: wp.array[wp.float64]
    terms: wp.array2d[wp.float64]
    recursive: bool
    supports_planar_inertia: bool
    planar_link_offsets: wp.array[int]
    masses: wp.array2d[MassProperties]
    rigid_group_sizes: wp.array[int]
    cached_physical_params: wp.array2d[wp.float64]
    has_cached_params: wp.array[int]
    accelerations: wp.array2d[Vec6d]
    reactions: wp.array2d[Vec6d]


@wp.func
def match_projection(
    workspace: DynamicsWorkspace,
    packed: wp.array2d[wp.float64],
    world: int,
    offset: int,
    num_dofs: int,
) -> bool:
    """Publish a projection or consume it once at an identical configuration.

    Args:
        workspace: Rollout storage shared by projection and dynamics.
        packed: Packed physical fields and stage inputs.
        world: Local world index.
        offset: Velocity aligned configuration offset.
        num_dofs: Number of velocity columns.

    Returns:
        Whether the preceding physical projection can supply this stage.
    """
    q = workspace.projected_configuration
    width = q.shape[1]
    if width == 0:
        return False
    first = offset + num_dofs - width
    reuse = not workspace.inertia_only
    for i in range(width):
        value = packed[world, first + i]
        if workspace.inertia_only:
            q[world, i] = value
        elif q[world, i] != value:
            reuse = False
    if not workspace.inertia_only:
        q[world, 0] = wp.float64(wp.nan)
    workspace.reuse_inertia[world] = wp.where(reuse, 1, 0)
    return reuse


@wp.func
def has_projection(workspace: DynamicsWorkspace, world: int) -> bool:
    """Check the match recorded by the world initialization kernel.

    Args:
        workspace: Mechanical storage for this stage.
        world: Local world index.

    Returns:
        Whether physical inertia is available for this world.
    """
    if workspace.reuse_inertia.shape[0] == 0:
        return False
    return workspace.reuse_inertia[world] != 0


@wp.func
def initialize_armature_and_passive_terms(
    dynamics_workspace: DynamicsWorkspace,
    packed_params: wp.array2d[wp.float64],
    world: int,
    configuration_offset: int,
    num_dofs: int,
    parallel_assembly: bool = False,
) -> bool:
    """Initialize inertia and passive compensation in velocity order.

    Args:
        dynamics_workspace: Model offsets, coupling coefficients and scratch.
        packed_params: Packed physical inputs and state.
        world: Group row.
        configuration_offset: Index of the first configuration coordinate.
        num_dofs: Velocity width.
        parallel_assembly: Restore projected entries in the CUDA matrix kernel.

    Returns:
        True when scalar joint axes have unit length and planar reference
        strains contain only z curvature and x and y translational strain.
        Write armature and passive terms to the selected world row.
    """
    valid = bool(True)
    for i in range(dynamics_workspace.planar_link_offsets.shape[0]):
        index = dynamics_workspace.planar_link_offsets[i]
        if (
            packed_params[world, index + 1] != wp.float64(0.0)
            or packed_params[world, index + 2] != wp.float64(0.0)
            or packed_params[world, index + 6] != wp.float64(0.0)
        ):
            valid = False
    h = dynamics_workspace.dt
    passive = num_dofs * num_dofs + 2 * num_dofs
    if dynamics_workspace.recursive:
        passive = 0
    restore = not dynamics_workspace.recursive and has_projection(
        dynamics_workspace, world
    )
    clear_from = int(0)
    if restore and not parallel_assembly:
        clear_from = num_dofs * num_dofs
        for i in range(clear_from):
            dynamics_workspace.terms[world, i] = dynamics_workspace.projected_matrix[
                world, i
            ]
    for j in range(clear_from, dynamics_workspace.terms.shape[1]):
        dynamics_workspace.terms[world, j] = wp.float64(0.0)
    for j in range(dynamics_workspace.scalar_joint_offsets.shape[0]):
        index = dynamics_workspace.scalar_joint_offsets[j, 0]
        axis = dynamics_workspace.scalar_joint_offsets[j, 1]
        field = dynamics_workspace.scalar_joint_offsets[j, 2]
        direction = wp.vec3d(
            packed_params[world, axis],
            packed_params[world, axis + 1],
            packed_params[world, axis + 2],
        )
        if wp.abs(wp.length(direction) - wp.float64(1.0)) >= wp.float64(1e-5):
            valid = False
        slot = index * num_dofs + index
        if dynamics_workspace.recursive:
            slot = num_dofs + index
        if not restore:
            dynamics_workspace.terms[world, slot] = packed_params[
                world, field + layout.ARMATURE
            ]
        if dynamics_workspace.inertia_only:
            continue
        stiffness = packed_params[world, field + layout.STIFFNESS]
        damping = packed_params[world, field + layout.DAMPING]
        displacement = (
            packed_params[world, configuration_offset + index]
            - packed_params[world, field + layout.REST]
        )
        rate = packed_params[world, configuration_offset + num_dofs + index]
        effort = stiffness * displacement + damping * rate
        if h > wp.float64(0.0):
            effort += h * stiffness * rate
            dynamics_workspace.terms[world, slot] += h * (damping + h * stiffness)
        dynamics_workspace.terms[world, passive + index] = effort

    if dynamics_workspace.inertia_only:
        return valid
    # Visit only the nonzero pairs. Each row contributes its preload once.
    previous_row = int(-1)
    for entry in range(dynamics_workspace.impedance_entries.shape[0]):
        pair = dynamics_workspace.impedance_entries[entry]
        row = pair[0]
        column = pair[1]
        coefficients = dynamics_workspace.impedance_coefficients[entry]
        stiffness = coefficients[0]
        damping = coefficients[1]
        position = packed_params[world, configuration_offset + column]
        rate = packed_params[world, configuration_offset + num_dofs + column]
        effort = stiffness * position + damping * rate
        if row != previous_row:
            effort -= dynamics_workspace.impedance_preload[row]
            previous_row = row
        if h > wp.float64(0.0):
            effort += h * stiffness * rate
            correction = h * (damping + h * stiffness)
            if not dynamics_workspace.recursive:
                dynamics_workspace.terms[world, row * num_dofs + column] += correction
            elif row == column:
                dynamics_workspace.terms[world, num_dofs + row] += correction
            elif column < row:
                # Use the same lower triangle as the material stiffness.
                slot = (
                    2 * num_dofs
                    + row * dynamics_workspace.max_block_dofs
                    + row
                    - column
                )
                dynamics_workspace.terms[world, slot] += correction
        dynamics_workspace.terms[world, passive + row] += effort
    return valid


@wp.func
def sample(
    dynamics_workspace: DynamicsWorkspace,
    packed_params: wp.array2d[wp.float64],
    site: int,
    world: int,
    start: int,
    column: int,
) -> wp.float64:
    """Interpolate one packed physical property.

    Args:
        dynamics_workspace: Profile metadata.
        packed_params: Physical values.
        site: Quadrature index.
        world: Group row.
        start: Offset of the first value.
        column: Offset of interpolation metadata.

    Returns:
        The property at the quadrature point.
    """
    left = start + int(dynamics_workspace.mass_sites[site, column + 1])
    value = packed_params[world, left]
    if int(dynamics_workspace.mass_sites[site, column]) > 1:
        value += dynamics_workspace.mass_sites[site, column + 2] * (
            packed_params[world, left + 1] - value
        )
    return value


@wp.func
def eval_mass_site(
    dynamics_workspace: DynamicsWorkspace,
    motion_workspace: MotionWorkspace,
    packed_params: wp.array2d[wp.float64],
    world: int,
    configuration_offset: int,
    num_dofs: int,
    site: int,
) -> tuple[MassProperties, Vec6d, wp.float64]:
    """Evaluate central inertia and elastic stress at a mass site.

    Args:
        dynamics_workspace: Mass site descriptors and term buffers.
        motion_workspace: Motion nodes with local basis indices.
        packed_params: Physical parameters and state.
        world: Group row.
        configuration_offset: First configuration column.
        num_dofs: Velocity width.
        site: Mass site in quadrature or attachment order.

    Returns:
        Mass properties, stress and integration weight. A negative mass flags
        invalid input. A zero weight skips the passive force projection.
    """
    out = MassProperties()
    field = int(dynamics_workspace.mass_sites[site, layout.FIELD])
    shape = int(dynamics_workspace.mass_sites[site, layout.SHAPE])
    if shape == layout.BODY:
        out.mass = packed_params[world, field + layout.MASS]
        for a in range(3):
            out.com[a] = packed_params[world, field + layout.COM + a]
            for b in range(3):
                out.inertia_com[a, b] = packed_params[
                    world, field + layout.INERTIA_COM + a * 3 + b
                ]
        return out, Vec6d(), wp.float64(0.0)

    ds = (
        packed_params[world, int(dynamics_workspace.mass_sites[site, layout.LENGTH])]
        * dynamics_workspace.mass_sites[site, layout.WEIGHT]
    )
    rho = packed_params[world, field + layout.DENSITY]
    m = int(dynamics_workspace.mass_sites[site, layout.MATERIAL_COUNT])
    n = int(dynamics_workspace.mass_sites[site, layout.SECTION_COUNT])
    base = field + 1 + 2 * m
    young = sample(
        dynamics_workspace, packed_params, site, world, field + 1, layout.MATERIAL_COUNT
    )
    nu = sample(
        dynamics_workspace,
        packed_params,
        site,
        world,
        field + 1 + m,
        layout.MATERIAL_COUNT,
    )
    angle = sample(
        dynamics_workspace, packed_params, site, world, base, layout.SECTION_COUNT
    )
    h = sample(
        dynamics_workspace, packed_params, site, world, base + n, layout.SECTION_COUNT
    )
    w = h
    if shape != layout.CIRCLE:
        w = sample(
            dynamics_workspace,
            packed_params,
            site,
            world,
            base + 2 * n,
            layout.SECTION_COUNT,
        )
    hi = dynamics_workspace.mass_sites[site, layout.INNER_Y]
    wi = dynamics_workspace.mass_sites[site, layout.INNER_Z]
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
    if (
        dynamics_workspace.inertia_only
        or dynamics_workspace.rigid_group_sizes[site] != 0
    ):
        return out, Vec6d(), wp.float64(0.0)
    node = motion_workspace.targets[site]
    first = int(motion_workspace.steps[node, traversal.START])
    stop = int(motion_workspace.steps[node, traversal.STOP])
    fraction = dynamics_workspace.mass_sites[site, layout.FRACTION]
    h = dynamics_workspace.dt
    delta_xi = Vec6d()
    for j in range(first, stop):
        coordinate = packed_params[world, configuration_offset + j]
        if h > wp.float64(0.0):
            coordinate += h * packed_params[world, configuration_offset + num_dofs + j]
        delta_xi += (
            strain_basis_column(
                motion_workspace.steps,
                motion_workspace.strain_basis,
                world,
                packed_params[
                    world, int(motion_workspace.steps[node, traversal.FIELD])
                ],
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
    if dynamics_workspace.compute_stiffness or h > wp.float64(0.0):
        # The constitutive law is linear in the active strain coefficients.
        # Contract only the basis columns belonging to this material cell.
        for j in range(first, stop):
            row_basis = strain_basis_column(
                motion_workspace.steps,
                motion_workspace.strain_basis,
                world,
                packed_params[
                    world, int(motion_workspace.steps[node, traversal.FIELD])
                ],
                node,
                j,
                fraction,
                traversal.END,
            )
            column_moment = angular_modulus * angular_part(row_basis)
            force = linear_modulus * linear_part(row_basis)
            end = stop
            if (
                dynamics_workspace.recursive
                or dynamics_workspace.site_stiffness_ranges.shape[0] > 0
            ):
                end = j + 1
            for k in range(first, end):
                column_basis = strain_basis_column(
                    motion_workspace.steps,
                    motion_workspace.strain_basis,
                    world,
                    packed_params[
                        world, int(motion_workspace.steps[node, traversal.FIELD])
                    ],
                    node,
                    k,
                    fraction,
                    traversal.END,
                )
                stiffness_entry = ds * (
                    wp.dot(angular_part(column_basis), column_moment)
                    + wp.dot(linear_part(column_basis), force)
                )
                if dynamics_workspace.compute_stiffness:
                    dynamics_workspace.terms[world, j * num_dofs + k] += stiffness_entry
                elif dynamics_workspace.site_stiffness_ranges.shape[0] > 0:
                    # CUDA projects sites concurrently. Give each a private
                    # triangle so assembly can reduce them in quadrature order.
                    row = j - first
                    slot = (
                        dynamics_workspace.site_stiffness_ranges[site][2]
                        + row * (row + 1) // 2
                        + k
                        - first
                    )
                    dynamics_workspace.site_inertia_corrections[slot, world] = (
                        h * h * stiffness_entry
                    )
                elif dynamics_workspace.recursive:
                    # Store lower diagonals relative to the row. A block may
                    # include several sites with different starting indices.
                    slot = 2 * num_dofs + j * dynamics_workspace.max_block_dofs + j - k
                    dynamics_workspace.terms[world, slot] += h * h * stiffness_entry
                else:
                    dynamics_workspace.terms[world, j * num_dofs + k] += (
                        h * h * stiffness_entry
                    )
        if dynamics_workspace.compute_stiffness:
            return out, Vec6d(), wp.float64(0.0)
    bending = angular_modulus * angular_part(delta_xi)
    tension = linear_modulus * linear_part(delta_xi)
    stress = Vec6d(
        bending[0], bending[1], bending[2], tension[0], tension[1], tension[2]
    )
    return out, stress, ds


@wp.func
def resolve_cuda_site_index(
    dynamics_workspace: DynamicsWorkspace, projected_site: int
) -> int:
    """Resolve a projected row in the original quadrature table.

    Args:
        dynamics_workspace: Projection layout for this model group.
        projected_site: Compact row after rigid aggregation.

    Returns:
        Original site index, using the first sample for a rigid link.
    """
    if dynamics_workspace.active_site_indices.shape[0] > 0:
        return dynamics_workspace.active_site_indices[projected_site]
    return projected_site


@wp.func
def eval_cuda_projection_site(
    dynamics_workspace: DynamicsWorkspace,
    motion_workspace: MotionWorkspace,
    packed_params: wp.array2d[wp.float64],
    world: int,
    configuration_offset: int,
    num_dofs: int,
    site: int,
) -> tuple[MassProperties, Vec6d, wp.float64]:
    """Read a cached rigid inertia or evaluate an independent mass site.

    Args:
        dynamics_workspace: Mass table and current rigid inertias.
        motion_workspace: Motion nodes and strain basis.
        packed_params: Physical parameters and state.
        world: Local world index.
        configuration_offset: Velocity aligned configuration start.
        num_dofs: Velocity width.
        site: Physical site index.

    Returns:
        Local mass properties, stress and material integration weight.
        Rigid aggregates have zero stress and weight.
    """
    if dynamics_workspace.rigid_group_sizes[site] > 0:
        return dynamics_workspace.masses[world, site], Vec6d(), wp.float64(0.0)
    return eval_mass_site(
        dynamics_workspace,
        motion_workspace,
        packed_params,
        world,
        configuration_offset,
        num_dofs,
        site,
    )


@wp.func
def accumulate_site_terms(
    dynamics_workspace: DynamicsWorkspace,
    motion_workspace: MotionWorkspace,
    packed_params: wp.array2d[wp.float64],
    world: int,
    configuration_offset: int,
    num_dofs: int,
    site: int,
) -> MassProperties:
    """Return the mass properties and add elastic effort at one mass site.

    A site is either a rod quadrature point or an attached rigid body.
    Only the quadrature point contributes elastic stress.

    Args:
        dynamics_workspace: Mass site descriptors and term buffers.
        motion_workspace: Motion nodes with local basis indices.
        packed_params: Physical parameters and state.
        world: Group row.
        configuration_offset: First configuration column.
        num_dofs: Velocity width.
        site: Mass site in quadrature or attachment order.

    Returns:
        Central mass properties with negative mass marking invalid input.
    """
    out, stress, ds = eval_mass_site(
        dynamics_workspace,
        motion_workspace,
        packed_params,
        world,
        configuration_offset,
        num_dofs,
        site,
    )
    if ds == wp.float64(0.0):
        return out
    node = motion_workspace.targets[site]
    first = int(motion_workspace.steps[node, traversal.START])
    stop = int(motion_workspace.steps[node, traversal.STOP])
    fraction = dynamics_workspace.mass_sites[site, layout.FRACTION]
    row = num_dofs * num_dofs + 2 * num_dofs
    if dynamics_workspace.recursive:
        row = 0
    for j in range(first, stop):
        column = strain_basis_column(
            motion_workspace.steps,
            motion_workspace.strain_basis,
            world,
            packed_params[world, int(motion_workspace.steps[node, traversal.FIELD])],
            node,
            j,
            fraction,
            traversal.END,
        )
        dynamics_workspace.terms[world, row + j] += ds * wp.dot(column, stress)
    return out


@wp.func
def point_dynamics(
    dynamics_workspace: DynamicsWorkspace,
    motion_workspace: MotionWorkspace,
    world: int,
    node: int,
    body: MassProperties,
    compute_coriolis: bool,
) -> tuple[wp.vec3d, wp.mat33d, wp.vec3d, wp.vec3d]:
    """Express a mass site's inertia and convective loads in world axes.

    Args:
        dynamics_workspace: Mechanical layout and inertia settings.
        motion_workspace: Motion at each attachment.
        world: Group row.
        node: Motion index for the site.
        body: Mass and inertia in the attached frame.
        compute_coriolis: Include convective loads.

    Returns:
        Center position, inertia about the center, acceleration and moment.
    """
    motion = motion_workspace.poses[world, node]
    position = motion.position + motion.rotation * body.com
    tensor = wp.mat33d()
    if dynamics_workspace.supports_planar_inertia:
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
    dynamics_workspace: DynamicsWorkspace,
    motion_workspace: MotionWorkspace,
    world: int,
    num_dofs: int,
    node: int,
    body: MassProperties,
    gravity: wp.vec3d,
    compute_inertia: bool,
    compute_coriolis: bool,
    compute_gravity: bool,
) -> None:
    """Project one center of mass into generalized coordinates.

    Args:
        dynamics_workspace: Output term buffers.
        motion_workspace: Poses, spatial velocities and Jacobian columns.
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
        dynamics_workspace, motion_workspace, world, node, body, compute_coriolis
    )
    coriolis_offset = num_dofs * num_dofs
    for a in range(num_dofs):
        first = point_column(motion_workspace.motion_columns[world, node, a], position)
        linear = linear_part(first)
        angular = angular_part(first)
        if compute_gravity:
            dynamics_workspace.terms[world, coriolis_offset + num_dofs + a] -= (
                body.mass * wp.dot(linear, gravity)
            )
        if compute_coriolis:
            dynamics_workspace.terms[world, coriolis_offset + a] += body.mass * wp.dot(
                linear, acceleration
            ) + wp.dot(angular, moment)
        if compute_inertia:
            for b in range(a + 1):
                second = point_column(
                    motion_workspace.motion_columns[world, node, b], position
                )
                value = body.mass * wp.dot(linear, linear_part(second))
                if dynamics_workspace.supports_planar_inertia:
                    value += first[2] * tensor[2, 2] * second[2]
                else:
                    value += wp.dot(angular, tensor * angular_part(second))
                dynamics_workspace.terms[world, a * num_dofs + b] += value
                if b != a:
                    dynamics_workspace.terms[world, b * num_dofs + a] += value


@wp.func
def update_cached_params(
    dynamics_workspace: DynamicsWorkspace,
    packed_params: wp.array2d[wp.float64],
    local_world_id: int,
) -> bool:
    """Update the physical inputs used to cache rigid link inertias.

    Args:
        dynamics_workspace: Mass site layout and cache for this model group.
        packed_params: Rows of physical fields followed by state and input.
        local_world_id: World row within this model group.

    Returns:
        True on first use or after a physical parameter edit, including an
        in-place device edit. False if this model has no rigid groups.
    """
    if dynamics_workspace.has_cached_params.shape[0] == 0:
        return False
    compute_rigid_inertia = dynamics_workspace.has_cached_params[local_world_id] == 0
    for field_index in range(dynamics_workspace.cached_physical_params.shape[1]):
        value = packed_params[local_world_id, field_index]
        if (
            compute_rigid_inertia
            or dynamics_workspace.cached_physical_params[local_world_id, field_index]
            != value
        ):
            compute_rigid_inertia = True
            dynamics_workspace.cached_physical_params[local_world_id, field_index] = (
                value
            )
    dynamics_workspace.has_cached_params[local_world_id] = 1
    return compute_rigid_inertia


@wp.func
def eval_site_mass_properties(
    dynamics_workspace: DynamicsWorkspace,
    motion_workspace: MotionWorkspace,
    packed_params: wp.array2d[wp.float64],
    local_world_id: int,
    configuration_offset: int,
    num_dofs: int,
    site_index: int,
    compute_rigid_inertia: bool,
) -> MassProperties:
    """Evaluate one independent site or the combined inertia of a rigid link.

    Args:
        dynamics_workspace: Mass site layout, elastic effort buffers and cached inertias.
        motion_workspace: Motion nodes and local basis indices.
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
    num_sites = dynamics_workspace.rigid_group_sizes[site_index]
    if num_sites == 0:
        return accumulate_site_terms(
            dynamics_workspace,
            motion_workspace,
            packed_params,
            local_world_id,
            configuration_offset,
            num_dofs,
            site_index,
        )
    if not compute_rigid_inertia:
        return dynamics_workspace.masses[local_world_id, site_index]
    body = MassProperties()
    length_offset = int(dynamics_workspace.mass_sites[site_index, layout.LENGTH])
    xi = Vec6d()
    for i in range(6):
        xi[i] = (
            packed_params[local_world_id, length_offset + 1 + i]
            * packed_params[local_world_id, length_offset]
        )
    eye = wp.diag(wp.vec3d(wp.float64(1.0)))
    for sample_index in range(site_index, site_index + num_sites):
        sample_mass = accumulate_site_terms(
            dynamics_workspace,
            motion_workspace,
            packed_params,
            local_world_id,
            configuration_offset,
            num_dofs,
            sample_index,
        )
        if sample_mass.mass < wp.float64(0.0):
            body.mass = wp.float64(-1.0)
            break
        frame = se3.exp(
            xi * dynamics_workspace.mass_sites[sample_index, layout.FRACTION]
        )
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
    dynamics_workspace.masses[local_world_id, site_index] = body
    return body
