# ruff: noqa: UP018
"""Joint, material and attached inertia projection for open trees."""

import warp as wp

from ...mechanics import layout, traversal
from ..math.lie_algebra import se3, so2
from ..math.spatial import Vec6d, angular_part, linear_part
from .mechanical_properties import (
    DynamicsWorkspace,
    MassProperties,
    SectionProperties,
    eval_section_properties,
    sectional_response,
)
from .motion import MotionWorkspace, load_column, load_motion, point_column
from .strain_basis import strain_basis_column, strain_basis_value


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
def has_coordinate_terms(workspace: DynamicsWorkspace) -> bool:
    """Identify coordinate terms initialized before mass projection.

    Args:
        workspace: Scalar joint and coordinate impedance descriptors.

    Returns:
        Whether the matrix or force buffers may already contain contributions.
    """
    return (
        workspace.scalar_joint_offsets.shape[0] > 0
        or workspace.impedance_entries.shape[0] > 0
    )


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
    # Parallel CUDA assembly reads coordinate terms only if present. The
    # fused rigid traversal still accumulates directly into the buffer.
    if (
        parallel_assembly
        and (
            not dynamics_workspace.recursive
            or dynamics_workspace.site_stiffness_ranges.shape[0] > 0
        )
        and not has_coordinate_terms(dynamics_workspace)
    ):
        clear_from = dynamics_workspace.terms.shape[1]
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
        if dynamics_workspace.force_only:
            continue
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

    if dynamics_workspace.inertia_only or dynamics_workspace.force_only:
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
def project_strain_force(
    motion: MotionWorkspace,
    packed_params: wp.array2d[wp.float64],
    world: int,
    node: int,
    coordinate: int,
    fraction: wp.float64,
    stress: Vec6d,
    ds: wp.float64,
) -> wp.float64:
    """Project the material wrench onto a strain coordinate at one mass site.

    Args:
        motion: Traversal and strain basis.
        packed_params: Physical fields for all worlds.
        world: Local world index.
        node: Material node at the sample.
        coordinate: Generalized velocity column.
        fraction: Normalized material abscissa.
        stress: Material wrench per unit length.
        ds: Quadrature weight in length units.

    Returns:
        Contribution to the passive force.
    """
    value = strain_basis_value(
        motion.steps,
        motion.strain_basis,
        world,
        packed_params[world, int(motion.steps[node, traversal.FIELD])],
        node,
        coordinate,
        fraction,
        traversal.END,
    )
    return ds * (value * stress[motion.strain_basis.components[coordinate]])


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
    """Evaluate central inertia and material stress at a mass site.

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
    cached = (
        dynamics_workspace.section_ready.shape[0] > 0
        and dynamics_workspace.rigid_group_sizes[site] == 0
    )
    ready = cached and dynamics_workspace.section_ready[site, world] != 0
    section = SectionProperties()
    if ready:
        section = dynamics_workspace.sections[site, world]
    else:
        section = eval_section_properties(
            dynamics_workspace, packed_params, world, site
        )
        if cached:
            dynamics_workspace.sections[site, world] = section
            if dynamics_workspace.dt == wp.float64(0.0):
                dynamics_workspace.section_ready[site, world] = 1
    out = section.mass_properties
    ds = section.weight
    if ds == wp.float64(0.0):
        return out, Vec6d(), ds
    if (
        dynamics_workspace.inertia_only
        or dynamics_workspace.force_only
        or dynamics_workspace.rigid_group_sizes[site] != 0
    ):
        return out, Vec6d(), wp.float64(0.0)
    node = motion_workspace.targets[site]
    first = int(motion_workspace.steps[node, traversal.START])
    stop = int(motion_workspace.steps[node, traversal.STOP])
    fraction = dynamics_workspace.mass_sites[site, layout.FRACTION]
    h = dynamics_workspace.dt
    delta_xi = Vec6d()
    values = motion_workspace.strain_basis.contractions
    contracted = values.shape[0] > 0 and motion_workspace.steps[
        node, traversal.SAMPLE_START
    ] >= wp.float64(0.0)
    rate = Vec6d()
    viscous = not dynamics_workspace.elastic_only and (
        section.viscosity_scales[0] != wp.float64(0.0)
        or dynamics_workspace.mass_sites[site, layout.PRESCRIBED] != wp.float64(0.0)
    )
    if contracted:
        for component in range(6):
            slot = motion_workspace.strain_basis.component_slots[node, component]
            if slot >= 0:
                delta_xi[component] = values[slot, 4, world]
    if not contracted or viscous:
        length = packed_params[
            world, int(motion_workspace.steps[node, traversal.FIELD])
        ]
        for j in range(first, stop):
            component = motion_workspace.strain_basis.components[j]
            value = strain_basis_value(
                motion_workspace.steps,
                motion_workspace.strain_basis,
                world,
                length,
                node,
                j,
                fraction,
                traversal.END,
            )
            velocity = packed_params[world, configuration_offset + num_dofs + j]
            if not contracted:
                coordinate = packed_params[world, configuration_offset + j]
                if h > wp.float64(0.0):
                    coordinate += h * velocity
                delta_xi[component] += value * coordinate
            if viscous:
                rate[component] += value * velocity
    compute_matrix = (
        dynamics_workspace.compute_stiffness or dynamics_workspace.compute_damping
    )
    displacement_scale = h * h
    velocity_scale = h
    if dynamics_workspace.compute_stiffness:
        displacement_scale = wp.float64(1.0)
    if dynamics_workspace.compute_damping:
        velocity_scale = wp.float64(1.0)
    projected = dynamics_workspace.site_stiffness_ranges.shape[0] > 0
    if cached:
        dynamics_workspace.section_ready[site, world] = 1
    if compute_matrix or (h > wp.float64(0.0) and not (ready and projected)):
        # The constitutive law is linear in the active strain coefficients.
        # Contract only the basis columns belonging to this material cell.
        for j in range(first, stop):
            response = Vec6d()
            if not ready or compute_matrix:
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
                response = sectional_response(
                    dynamics_workspace.mass_sites,
                    packed_params,
                    site,
                    world,
                    section,
                    row_basis * displacement_scale,
                    row_basis * velocity_scale,
                )
            end = stop
            if dynamics_workspace.recursive or projected or h > wp.float64(0.0):
                end = j + 1
            for k in range(first, end):
                slot = int(0)
                if h > wp.float64(0.0):
                    row = j - first
                    slot = (
                        dynamics_workspace.stiffness_offsets[site]
                        + row * (row + 1) // 2
                        + k
                        - first
                    )
                material_entry = wp.float64(0.0)
                if not ready or compute_matrix:
                    material_entry = project_strain_force(
                        motion_workspace,
                        packed_params,
                        world,
                        node,
                        k,
                        fraction,
                        response,
                        ds,
                    )
                if compute_matrix:
                    dynamics_workspace.terms[world, j * num_dofs + k] += material_entry
                else:
                    # Store one symmetric correction per site. CPU and fused
                    # kernels add it to fresh terms. CUDA reduces it separately.
                    if not ready:
                        dynamics_workspace.site_inertia_corrections[slot, world] = (
                            material_entry
                        )
                    if not projected:
                        value = dynamics_workspace.site_inertia_corrections[slot, world]
                        if dynamics_workspace.recursive:
                            index = (
                                2 * num_dofs
                                + j * dynamics_workspace.max_block_dofs
                                + j
                                - k
                            )
                            dynamics_workspace.terms[world, index] += value
                        else:
                            dynamics_workspace.terms[world, j * num_dofs + k] += value
                            if j != k:
                                dynamics_workspace.terms[world, k * num_dofs + j] += (
                                    value
                                )
        if compute_matrix:
            return out, Vec6d(), wp.float64(0.0)
    if dynamics_workspace.damping_force_only:
        delta_xi = Vec6d()
    stress = sectional_response(
        dynamics_workspace.mass_sites,
        packed_params,
        site,
        world,
        section,
        delta_xi,
        rate,
    )
    return out, stress, ds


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
    """Return the mass properties and add passive effort at one mass site.

    A site is either a rod quadrature point or an attached rigid body.
    Only the quadrature point contributes material stress.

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
    if dynamics_workspace.damping_force_only:
        row = num_dofs * num_dofs
    if dynamics_workspace.recursive:
        row = 0
    for j in range(first, stop):
        dynamics_workspace.terms[world, row + j] += project_strain_force(
            motion_workspace, packed_params, world, node, j, fraction, stress, ds
        )
    return out


@wp.func
def planar_point_dynamics(
    motion_workspace: MotionWorkspace,
    world: int,
    node: int,
    body: MassProperties,
    compute_coriolis: bool,
) -> tuple[wp.vec2d, wp.vec3d]:
    """Evaluate the center position and planar convective wrench.

    Args:
        motion_workspace: Planar motion buffers.
        world: Local world index.
        node: Attachment node.
        body: Mass and inertia about the local center.
        compute_coriolis: Include centripetal and tangential acceleration.

    Returns:
        Center position and moment about the center followed by xy force.
    """
    motion = motion_workspace.planar_poses[world, node]
    center = motion.position + so2.rotate(
        motion.rotation, wp.vec2d(body.com[0], body.com[1])
    )
    wrench = wp.vec3d()
    if compute_coriolis:
        velocity = point_column(motion.velocity, center)
        bias = point_column(motion.bias_acceleration, center)
        wrench = wp.vec3d(
            body.inertia_com[2, 2] * bias[0],
            body.mass * (bias[1] - velocity[0] * velocity[2]),
            body.mass * (bias[2] + velocity[0] * velocity[1]),
        )
    return center, wrench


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
    motion = load_motion(motion_workspace, world, node)
    position = motion.position + motion.rotation * body.com
    tensor = wp.mat33d()
    if dynamics_workspace.gravity_only:
        return position, tensor, wp.vec3d(), wp.vec3d()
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
    if motion_workspace.planar_columns.shape[0] > 0:
        center, wrench = planar_point_dynamics(
            motion_workspace, world, node, body, compute_coriolis
        )
        offset = num_dofs * num_dofs
        indices = motion_workspace.active_dof_ranges[node]
        for i in range(indices[0]):
            u = i
            if indices[1] >= 0:
                u = motion_workspace.active_velocity_dofs[indices[1] + i]
            left = point_column(motion_workspace.planar_columns[world, node, u], center)
            if compute_gravity:
                dynamics_workspace.terms[world, offset + num_dofs + u] -= body.mass * (
                    left[1] * gravity[0] + left[2] * gravity[1]
                )
            if compute_coriolis:
                dynamics_workspace.terms[world, offset + u] += wp.dot(left, wrench)
            if compute_inertia:
                for j in range(i + 1):
                    v = j
                    if indices[1] >= 0:
                        v = motion_workspace.active_velocity_dofs[indices[1] + j]
                    right = point_column(
                        motion_workspace.planar_columns[world, node, v], center
                    )
                    entry = (
                        body.mass * (left[1] * right[1] + left[2] * right[2])
                        + left[0] * body.inertia_com[2, 2] * right[0]
                    )
                    dynamics_workspace.terms[world, u * num_dofs + v] += entry
                    if u != v:
                        dynamics_workspace.terms[world, v * num_dofs + u] += entry
        return
    position, tensor, acceleration, moment = point_dynamics(
        dynamics_workspace, motion_workspace, world, node, body, compute_coriolis
    )
    coriolis_offset = num_dofs * num_dofs
    active = motion_workspace.active_dof_ranges[node]
    for row in range(active[0]):
        a = row
        if active[1] >= 0:
            a = motion_workspace.active_velocity_dofs[active[1] + row]
        first = point_column(load_column(motion_workspace, world, node, a), position)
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
            for column in range(row + 1):
                b = column
                if active[1] >= 0:
                    b = motion_workspace.active_velocity_dofs[active[1] + column]
                second = point_column(
                    load_column(motion_workspace, world, node, b), position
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
