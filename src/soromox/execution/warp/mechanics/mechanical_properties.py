# ruff: noqa: UP018
"""Physical properties shared by the Warp mechanics kernels."""

import warp as wp

from ...mechanics import layout
from ..math.lie_algebra import so3
from ..math.spatial import Vec6d

MATERIAL_SECTION, RIGID_AGGREGATE, ATTACHED_BODY = 1, 2, 3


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
class SectionProperties:
    """Integrated inertia and elastic moduli at a rod sample.

    Attributes:
        mass_properties: Central inertia and mass in local axes.
        angular_modulus: Twist and bending stiffness in section axes.
        linear_modulus: Extension and shear stiffness in section axes.
        weight: Integration weight in meters.
    """

    mass_properties: MassProperties
    angular_modulus: wp.mat33d
    linear_modulus: wp.mat33d
    weight: wp.float64


@wp.struct
class DynamicsWorkspace:
    """Physical fields and output buffers for one group of worlds.

    Attributes:
        recursive: Whether to use spatial force recursion.
        supports_planar_inertia: Whether planar projection preserves the complete system inertia.
        force_only: Project one generalized force without inertia or passive terms.
        gravity_only: Omit velocity and acceleration during gravity projection.
        inertia_only: Factor physical inertia without computing free acceleration.
        compute_stiffness: Whether to assemble elastic stiffness terms.
        dt: Step duration for implicit passive loads, or zero.
        max_block_dofs: Local column capacity for recursive step corrections.
        mass_sites: Quadrature and mass site descriptors in traversal order.
        active_site_indices: Map from projected rows to physical mass sites.
            Empty when both orders agree.
        rigid_group_sizes: Number of quadrature sites at the first site of each
            rigid link, -1 at absorbed sites and 0 at independent sites.
        planar_link_offsets: Link parameter blocks subject to planar strain checks.
        scalar_joint_offsets: Velocity index, axis offset and passive field offset per scalar joint.
        impedance_entries: Nonzero stiffness or damping pairs in row-major order.
        impedance_coefficients: Stiffness and damping for each nonzero pair.
        impedance_preload: Spring preload in generalized velocity order.
        elastic_energy_offset: Constant elastic energy contribution in joules.
        property_ranges: Packed field bounds and the property affected by edits.
        cached_physical_params: Packed physical inputs used to compute each
            world's material and rigid properties. Excludes state and control.
        has_cached_params: Whether each world has initialized its parameter row.
        sections: Material properties by site and world.
        section_ready: Whether the site properties and implicit correction are current.
        stiffness_offsets: Local lower triangle offsets for the implicit method.
        site_stiffness_ranges: First coordinate, exclusive end and storage offset per
            CUDA site for material force and implicit stiffness projection.
        material_correction_rows: First column, storage offset and bounds in material_correction_sites.
        material_correction_sites: Contributing mass sites in quadrature order per row.
        site_inertia_corrections: Packed lower triangles of the site corrections by world.
        material_inertia_corrections: Summed implicit inertia corrections per active pair and world.
        refresh_material_corrections: Whether to recompute sums after this world's physical edits.
        projected_configuration: Configuration saved by velocity projection, empty outside a bilateral rollout.
        projected_matrix: Physical dense inertia including armature, before factorization.
        reuse_inertia: Whether each world has a matching projected configuration.
        projection_motion_codes: Validity of the final CPU projection traversal, empty for a fresh evaluation.
        masses: Site inertias indexed by world and site.
        accelerations: Spatial acceleration scratch by world and node.
        reactions: Reaction wrenches accumulated toward the root.
        terms: Writable mechanical results, one row per world.
    """

    recursive: bool
    supports_planar_inertia: bool
    force_only: bool
    gravity_only: bool
    inertia_only: bool
    compute_stiffness: bool
    dt: wp.float64
    max_block_dofs: int
    mass_sites: wp.array2d[wp.float64]
    active_site_indices: wp.array[int]
    rigid_group_sizes: wp.array[int]
    planar_link_offsets: wp.array[int]
    scalar_joint_offsets: wp.array2d[int]
    impedance_entries: wp.array[wp.vec2i]
    impedance_coefficients: wp.array[wp.vec2d]
    impedance_preload: wp.array[wp.float64]
    elastic_energy_offset: wp.float64
    property_ranges: wp.array[wp.vec3i]
    cached_physical_params: wp.array2d[wp.float64]
    has_cached_params: wp.array[int]
    sections: wp.array2d[SectionProperties]
    section_ready: wp.array2d[int]
    stiffness_offsets: wp.array[int]
    site_stiffness_ranges: wp.array[wp.vec3i]
    material_correction_rows: wp.array[wp.vec4i]
    material_correction_sites: wp.array[int]
    site_inertia_corrections: wp.array2d[wp.float64]
    material_inertia_corrections: wp.array2d[wp.float64]
    refresh_material_corrections: wp.array[int]
    projected_configuration: wp.array2d[wp.float64]
    projected_matrix: wp.array2d[wp.float64]
    reuse_inertia: wp.array[int]
    projection_motion_codes: wp.array[int]
    masses: wp.array2d[MassProperties]
    accelerations: wp.array2d[Vec6d]
    reactions: wp.array2d[Vec6d]
    terms: wp.array2d[wp.float64]


@wp.func
def rectangular_shear_area(
    depth: wp.float64,
    breadth: wp.float64,
    inner_depth: wp.float64,
    inner_breadth: wp.float64,
) -> wp.float64:
    """Integrate Jourawski stress over webs and flanges.

    Args:
        depth: Outer dimension along the force [m].
        breadth: Perpendicular dimension [m].
        inner_depth: Cavity depth [m].
        inner_breadth: Cavity breadth [m].

    Returns:
        Effective transverse shear area [m²].
    """
    one = wp.float64(1.0)
    a, b = inner_depth / depth, inner_breadth / breadth
    strip, web = one - a, one - b
    x, y = strip * (one + a), web * a * a
    central = (
        a
        / web
        * (x * x + wp.float64(4.0 / 3.0) * x * y + wp.float64(8.0 / 15.0) * y * y)
    )
    outer = (
        strip
        * strip
        * strip
        * (wp.float64(4.0 / 3.0) - strip + strip * strip / wp.float64(5.0))
    )
    moment = one - b * a * a * a
    return depth * breadth * wp.float64(4.0 / 9.0) * moment * moment / (central + outer)


@wp.func
def ellipse_shear_factor(a: wp.float64, b: wp.float64, nu: wp.float64) -> wp.float64:
    """Calculate the solid ellipse Cowper correction.

    Args:
        a: Semiaxis along the shear force [m].
        b: Perpendicular semiaxis [m].
        nu: Poisson ratio.

    Returns:
        Dimensionless effective area fraction.
    """
    r = (b / a) * (b / a)
    return (
        wp.float64(12.0)
        * (wp.float64(1.0) + nu)
        * (wp.float64(3.0) + r)
        / (
            wp.float64(40.0)
            + wp.float64(37.0) * nu
            + (wp.float64(16.0) + wp.float64(10.0) * nu) * r
            + nu * r * r
        )
    )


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
def eval_section_properties(
    dynamics_workspace: DynamicsWorkspace,
    packed_params: wp.array2d[wp.float64],
    world: int,
    site: int,
) -> SectionProperties:
    """Sample one cross section independently of the current motion.

    Args:
        dynamics_workspace: Mass site and material descriptors.
        packed_params: Physical input rows.
        world: Local world index.
        site: Quadrature site or attached body index.

    Returns:
        Site properties with negative mass on a domain error.
    """
    section = SectionProperties()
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
        section.mass_properties = out
        return section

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
    second = sample(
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
    nu = second
    if dynamics_workspace.mass_sites[site, layout.SHEAR_MODULUS_INPUT] != zero:
        if second <= zero:
            out.mass = -one
            section.mass_properties = out
            return section
        nu = young / (two * second) - one
    if (
        ds <= zero
        or h <= hi
        or w <= wi
        or rho < zero
        or young <= zero
        or nu <= -one
        or nu > wp.float64(0.5)
    ):
        out.mass = -one
        section.mass_properties = out
        return section
    data = dynamics_workspace.mass_sites
    area = h * w - hi * wi
    divisor = wp.float64(12.0)
    pi = wp.float64(3.141592653589793)
    scale = one
    if shape != layout.RECTANGLE:
        scale = pi
        divisor = four
    area *= scale
    iy = (h * w * w * w - hi * wi * wi * wi) * scale / divisor
    iz = (w * h * h * h - wi * hi * hi * hi) * scale / divisor
    torsion = data[site, layout.TORSION]
    if torsion < zero:
        torsion = iy + iz
    elif torsion == zero:
        if shape == layout.RECTANGLE:
            t = wp.min(h, w) / two
            if hi > zero:
                t = (h - hi) / two
                if wp.abs(h - hi - (w - wi)) > wp.float64(1.0e-6) * (
                    w - wi
                ) + wp.float64(1.0e-7) * wp.max(h, w):
                    out.mass = -one
                    section.mass_properties = out
                    return section
            perimeter = two * (h + w - two * t)
            mid = (h - t) * (w - t)
            torsion = (
                four * mid * mid * t / perimeter
                + perimeter * t * t * t / wp.float64(3.0)
            )
        else:
            torsion = four * iy * iz / (iy + iz)
    sy, sz = area * data[site, layout.SHEAR_Y], area * data[site, layout.SHEAR_Z]
    if data[site, layout.TABLE_Y] > zero:  # noqa: SIM102
        if (
            wp.abs(h - data[site, layout.TABLE_Y]) > wp.float64(2.0e-7) * h
            or wp.abs(w - data[site, layout.TABLE_Z]) > wp.float64(2.0e-7) * w
        ):
            out.mass = -one
            section.mass_properties = out
            return section
    if sy == zero:
        if shape == layout.CIRCLE:
            ratio = (hi / h) * (hi / h)
            term = (one + ratio) * (one + ratio)
            sy = (
                area
                * wp.float64(6.0)
                * (one + nu)
                * term
                / (
                    (wp.float64(7.0) + wp.float64(6.0) * nu) * term
                    + (wp.float64(20.0) + wp.float64(12.0) * nu) * ratio
                )
            )
            sz = sy
        elif shape == layout.RECTANGLE:
            sy = rectangular_shear_area(h, w, hi, wi)
            sz = rectangular_shear_area(w, h, wi, hi)
        elif hi > zero:
            sy = (
                area
                * (one + nu)
                / (data[site, layout.COMPLIANCE_Y] + nu * data[site, layout.SLOPE_Y])
            )
            sz = (
                area
                * (one + nu)
                / (data[site, layout.COMPLIANCE_Z] + nu * data[site, layout.SLOPE_Z])
            )
        else:
            sy = area * ellipse_shear_factor(h, w, nu)
            sz = area * ellipse_shear_factor(w, h, nu)
    if sy <= zero or sz <= zero or torsion <= zero:
        out.mass = -one
        section.mass_properties = out
        return section
    rotation = so3.exp(wp.vec3d(angle, zero, zero))
    out.mass = rho * area * ds
    out.inertia_com = (
        rotation
        * wp.diag(wp.vec3d(iy + iz, iy, iz) * (rho * ds))
        * wp.transpose(rotation)
    )
    shear = young / (two * (one + nu))
    if data[site, layout.SHEAR_MODULUS_INPUT] != zero:
        shear = second
    angular_modulus = (
        rotation
        * wp.diag(wp.vec3d(shear * torsion, young * iy, young * iz))
        * wp.transpose(rotation)
    )
    linear_modulus = (
        rotation
        * wp.diag(wp.vec3d(young * area, shear * sy, shear * sz))
        * wp.transpose(rotation)
    )
    section.mass_properties = out
    section.angular_modulus = angular_modulus
    section.linear_modulus = linear_modulus
    section.weight = ds
    return section


@wp.func
def update_cached_params(
    dynamics_workspace: DynamicsWorkspace,
    packed_params: wp.array2d[wp.float64],
    local_world_id: int,
) -> bool:
    """Update the physical inputs used to cache mechanical properties.

    Args:
        dynamics_workspace: Mass site layout and cache for this model group.
        packed_params: Rows of physical fields followed by state and input.
        local_world_id: World row within this model group.

    Returns:
        True when the rigid aggregate must be evaluated again.
    """
    if dynamics_workspace.has_cached_params.shape[0] == 0:
        return False
    initial = dynamics_workspace.has_cached_params[local_world_id] == 0
    refresh_rigid = initial
    refresh_material = initial
    refresh_body = initial
    for index in range(dynamics_workspace.property_ranges.shape[0]):
        bounds = dynamics_workspace.property_ranges[index]
        changed = bool(False)
        for field_index in range(bounds[0], bounds[1]):
            value = packed_params[local_world_id, field_index]
            if (
                initial
                or dynamics_workspace.cached_physical_params[
                    local_world_id, field_index
                ]
                != value
            ):
                changed = True
                dynamics_workspace.cached_physical_params[
                    local_world_id, field_index
                ] = value
        if changed:
            if bounds[2] == RIGID_AGGREGATE:
                refresh_rigid = True
            elif bounds[2] == MATERIAL_SECTION:
                refresh_material = True
            else:
                refresh_body = True
    dynamics_workspace.has_cached_params[local_world_id] = 1
    if dynamics_workspace.refresh_material_corrections.shape[0] > 0:
        dynamics_workspace.refresh_material_corrections[local_world_id] = wp.where(
            refresh_material, 1, 0
        )
    if refresh_material or refresh_body:
        for site in range(dynamics_workspace.section_ready.shape[0]):
            body = int(dynamics_workspace.mass_sites[site, layout.SHAPE]) == layout.BODY
            if (body and refresh_body) or (not body and refresh_material):
                dynamics_workspace.section_ready[site, local_world_id] = 0
    return refresh_rigid
