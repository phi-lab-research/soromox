"""Native Warp preparation of length, section, inertia and constitutive operands."""

import warp as wp

from soromox.execution.warp.common.recorded import make_recorded_kernel
from soromox.execution.warp.cross_sections import rod_section_values


@wp.func
def _profile(
    coeff: wp.array2d[wp.float64],
    starts: wp.array2d[wp.int32],
    counts: wp.array2d[wp.int32],
    segment: int,
    dimension: int,
    x: wp.float64,
) -> wp.float64:
    """Evaluate a constant or linear section dimension on a segment.

    Args:
        coeff: Section-profile coefficients (segments, packed coefficients), in
            meters.
        starts: Starting coefficient indices (segments, dimensions); negative
            entries denote absent dimensions.
        counts: Coefficient counts per segment/dimension: one constant or two
            endpoints.
        segment: Segment whose section profile is evaluated.
        dimension: Outer dimension, wall thickness or inner semiaxis slot.
        x: Normalized position along the segment in [0, 1].

    Returns:
        result (wp.float64): Section dimension in meters, or zero when the dimension is
            absent.
    """
    start = starts[segment, dimension]
    value = wp.float64(0.0)
    if start >= 0:
        value = coeff[segment, start]
        if counts[segment, dimension] == 2:
            value += x * (coeff[segment, start + 1] - value)
    return value


@wp.func
def _segment_start(length: wp.array[wp.float64], segment: int) -> wp.float64:
    """Sum physical lengths preceding one segment.

    Args:
        length: Positive segment lengths [m].
        segment: Segment index whose start position is requested.

    Returns:
        result (wp.float64): Arc-length position [m] of the segment start.
    """
    value = wp.float64(0.0)
    for i in range(segment):
        value += length[i]
    return value


@wp.struct
class _DesignData:
    """Physical leaves, fixed model metadata and retained preparation buffers.

    S, Q, L and I denote segments, padded interior quadrature points, padded local
    basis columns and internal DOFs. Leaves are read-only during recording; derived
    outputs are disjoint arena views.

    Attributes:
        cross_section_coefficients: Input packed constant/linear section dimensions
            (S, coefficients) [m].
        profile_starts: Starting coefficient index per segment and dimension, or -1
            for absent dimensions.
        profile_counts: One or two coefficients per populated profile dimension.
        geometry: CrossSectionGeometry integer per segment.
        hollow: Per-segment cavity mode: 0 solid, 1 wall, 2 explicit inner axes.
        shear_law: Per-segment flag selecting effective-area rather than uniform
            shear.
        torsion_law: Per-segment flag selecting Saint-Venant rather than polar-
            moment torsion.
        normalized_points: Fixed interior quadrature positions (S, Q) on [0, 1].
        young_modulus: Input Young's modulus per segment [Pa].
        shear_modulus: Input shear modulus per segment [Pa].
        material_damping: Input Kelvin–Voigt viscosity per segment [Pa s].
        mass_diag: Writable unit-density section diagonals (S, Q, 6).
        elastic_diag: Writable stiffness diagonals (S, Q, 6).
        damping_diag: Writable viscous diagonals (S, Q, 6).
        raw_z1: Fixed unscaled first-endpoint sparse basis values (S * cells, L).
        raw_z2: Fixed unscaled second-endpoint sparse basis values (S * cells, L).
        rows: Spatial row occupied by each segment-local sparse column (S, L).
        length: Input segment lengths (S,) [m].
        cells: Cells per segment, including the two endpoint intervals.
        scale_rotations: Whether rotational basis rows are divided by segment
            length.
        z1: Writable scaled first-endpoint sparse basis values.
        z2: Writable scaled second-endpoint sparse basis values.
        raw_basis: Fixed unscaled interior basis (S, Q, 6, L).
        basis: Writable scaled interior basis (S, Q, 6, L).
        normalized_weights: Fixed quadrature weights (S, Q) on the normalized
            segment.
        physical: Writable physical arc-length positions (S, Q) [m].
        integration_weights: Writable physical quadrature weights (S, Q) [m].
        density: Input material density per segment [kg/m^3].
        sectional_inertia: Input explicit sectional spatial inertia (S, Q, 6, 6).
        inertia_mask: Flag selecting explicit rather than geometry-derived sectional
            inertia per segment.
        tip_inertia: Input spatial inertia attached to each segment tip (S, 6, 6).
        full: Whether inertias use full matrices and include tip items.
        masses: Writable weighted inertias: (S * Q, 6) for diagonal storage or (S *
            (Q + 1), 36) for full storage.
        mapping: Internal to segment-local coordinate map (S, I), with negative
            entries for absent coordinates.
        joint_stiffness: Fixed authored joint contribution (I, I).
        joint_damping: Fixed authored joint viscous contribution (I, I).
        stiffness: Output projected passive stiffness (I, I).
        damping_matrix: Output projected passive damping (I, I).
    """

    cross_section_coefficients: wp.array2d[wp.float64]
    profile_starts: wp.array2d[wp.int32]
    profile_counts: wp.array2d[wp.int32]
    geometry: wp.array[wp.int32]
    hollow: wp.array[wp.int32]
    shear_law: wp.array[wp.int32]
    torsion_law: wp.array[wp.int32]
    normalized_points: wp.array2d[wp.float64]
    young_modulus: wp.array[wp.float64]
    shear_modulus: wp.array[wp.float64]
    material_damping: wp.array[wp.float64]
    mass_diag: wp.array3d[wp.float64]
    elastic_diag: wp.array3d[wp.float64]
    damping_diag: wp.array3d[wp.float64]
    raw_z1: wp.array2d[wp.float64]
    rows: wp.array2d[wp.int32]
    length: wp.array[wp.float64]
    cells: int
    scale_rotations: bool
    z1: wp.array2d[wp.float64]
    raw_basis: wp.array4d[wp.float64]
    basis: wp.array4d[wp.float64]
    normalized_weights: wp.array2d[wp.float64]
    physical: wp.array2d[wp.float64]
    integration_weights: wp.array2d[wp.float64]
    density: wp.array[wp.float64]
    sectional_inertia: wp.array4d[wp.float64]
    inertia_mask: wp.array[wp.int32]
    tip_inertia: wp.array3d[wp.float64]
    full: bool
    masses: wp.array2d[wp.float64]
    mapping: wp.array2d[wp.int32]
    joint_stiffness: wp.array2d[wp.float64]
    joint_damping: wp.array2d[wp.float64]
    stiffness: wp.array2d[wp.float64]
    damping_matrix: wp.array2d[wp.float64]
    raw_z2: wp.array2d[wp.float64]
    z2: wp.array2d[wp.float64]


@wp.func
def _section_values_at(frame: _DesignData, segment: int, x: wp.float64):
    """Evaluate the section law for preparation and physical validation.

    Args:
        frame: Physical inputs and section metadata for one rod.
        segment: Segment containing the sample.
        x: Fraction of the segment length measured from its base.

    Returns:
        Inertia and unit Young, shear and viscosity diagonals at the sample.
    """
    coeff = frame.cross_section_coefficients
    starts = frame.profile_starts
    counts = frame.profile_counts
    geometry = frame.geometry
    hollow = frame.hollow
    shear = frame.shear_law
    torsion = frame.torsion_law
    young = frame.young_modulus
    shear_mod = frame.shear_modulus
    a = _profile(coeff, starts, counts, segment, 0, x)
    b = _profile(coeff, starts, counts, segment, 1, x)
    t = _profile(coeff, starts, counts, segment, 2, x)
    ai = wp.float64(0.0)
    bi = wp.float64(0.0)
    geom = geometry[segment]
    if hollow[segment] == 2:
        ai = t
        bi = _profile(coeff, starts, counts, segment, 3, x)
    elif hollow[segment] != 0:
        ai = a - wp.float64(2.0) * t
        bi = b - wp.float64(2.0) * t
        if geom != 1:
            ai = a - t
            bi = b - t
    nu = young[segment] / (wp.float64(2.0) * shear_mod[segment]) - wp.float64(1.0)
    return rod_section_values(
        geom,
        shear[segment] != 0,
        torsion[segment] != 0,
        hollow[segment] != 0,
        wp.vec2d(a, b),
        wp.vec2d(ai, bi),
        nu,
    )


@wp.func
def _sections(frame: _DesignData, index: int):
    """Evaluate physical section and constitutive diagonals at one point.

    Args:
        frame: One rod's physical inputs, fixed topology and retained derived
            arrays.
        index: Flattened (segment, interior quadrature point) index.

    Returns:
        result (None): Writes mass_diag, elastic_diag and damping_diag at that point.
    """
    points = frame.normalized_points
    young = frame.young_modulus
    shear_mod = frame.shear_modulus
    damping = frame.material_damping
    mass_diag = frame.mass_diag
    elastic_diag = frame.elastic_diag
    damping_diag = frame.damping_diag
    segment, point = index // points.shape[1], index % points.shape[1]
    x = points[segment, point]
    md, unit_young, unit_shear, unit_damping = _section_values_at(frame, segment, x)
    kd = young[segment] * unit_young + shear_mod[segment] * unit_shear
    dd = damping[segment] * unit_damping
    for row in range(6):
        mass_diag[segment, point, row] = md[row]
        elastic_diag[segment, point, row] = kd[row]
        damping_diag[segment, point, row] = dd[row]


@wp.func
def _scale_sparse(frame: _DesignData, index: int):
    """Apply length scaling to one sparse cell-basis endpoint value.

    Args:
        frame: One rod's physical inputs, fixed topology and retained derived
            arrays.
        index: Flattened (endpoint, cell, local column) index, with endpoint
            selecting z1 or z2.

    Returns:
        result (None): Writes z1 or z2; only rotational rows are divided by length when
            configured.
    """
    size = frame.raw_z1.shape[0] * frame.raw_z1.shape[1]
    item, local = (index % size) // frame.raw_z1.shape[1], index % frame.raw_z1.shape[1]
    segment = item // frame.cells
    value = wp.float64(0.0)
    if index < size:
        value = frame.raw_z1[item, local]
    else:
        value = frame.raw_z2[item, local]
    if (
        frame.scale_rotations
        and frame.rows[segment, local] >= 0
        and frame.rows[segment, local] < 3
    ):
        value /= frame.length[segment]
    if index < size:
        frame.z1[item, local] = value
    else:
        frame.z2[item, local] = value


@wp.func
def _scale_basis(frame: _DesignData, index: int):
    """Apply length scaling to one dense quadrature-basis entry.

    Args:
        frame: One rod's physical inputs, fixed topology and retained derived
            arrays.
        index: Flattened (segment, point, spatial row, local column) index.

    Returns:
        result (None): Writes basis at the selected entry.
    """
    raw = frame.raw_basis
    length = frame.length
    scale = frame.scale_rotations
    result = frame.basis
    segment = index // (raw.shape[1] * 6 * raw.shape[3])
    point, row, local = (
        (index // (6 * raw.shape[3])) % raw.shape[1],
        (index // raw.shape[3]) % 6,
        index % raw.shape[3],
    )
    value = raw[segment, point, row, local]
    if scale and row < 3:
        value /= length[segment]
    result[segment, point, row, local] = value


@wp.func
def _quadrature(frame: _DesignData, index: int):
    """Convert normalized quadrature positions and weights to physical values.

    Args:
        frame: One rod's physical inputs, fixed topology and retained derived
            arrays.
        index: Flattened (segment, interior point) index.

    Returns:
        result (None): Writes physical arc-length positions and integration_weights.
    """
    length = frame.length
    points = frame.normalized_points
    weights = frame.normalized_weights
    physical = frame.physical
    integration_weights = frame.integration_weights
    segment, point = index // points.shape[1], index % points.shape[1]
    physical[segment, point] = (
        _segment_start(length, segment) + length[segment] * points[segment, point]
    )
    integration_weights[segment, point] = length[segment] * weights[segment, point]


@wp.func
def _inertias(frame: _DesignData, index: int):
    """Form one weighted sectional or tip-inertia entry.

    Args:
        frame: One rod's physical inputs, fixed topology and retained derived
            arrays.
        index: Flattened (inertia item, stored element) index; elements have
            diagonal or full layout.

    Returns:
        result (None): Writes masses, applying the explicit-sectional-inertia mask and
            tip
            layout.
    """
    diagonal = frame.mass_diag
    density = frame.density
    weights = frame.integration_weights
    custom = frame.sectional_inertia
    mask = frame.inertia_mask
    tip = frame.tip_inertia
    full = frame.full
    result = frame.masses
    item, element = index // result.shape[1], index % result.shape[1]
    points = weights.shape[1]
    stride = points
    if full:
        stride += 1
    segment = item // stride
    point = item % stride
    row = element
    col = element
    if full:
        row = element // 6
        col = element % 6
    value = wp.float64(0.0)
    if point < points:
        if row == col:
            value = diagonal[segment, point, row] * density[segment]
        if mask[segment] != 0:
            value = custom[segment, point, row, col]
        value *= weights[segment, point]
    else:
        value = tip[segment, row, col]
    result[item, element] = value


@wp.func
def _project_passive(frame: _DesignData, index: int):
    """Project section constitutive diagonals into one passive matrix entry.

    Args:
        frame: One rod's physical inputs, fixed topology and retained derived
            arrays.
        index: Flattened (internal coordinate row, internal coordinate column)
            index.

    Returns:
        result (None): Writes stiffness and damping_matrix, including the authored joint
            contributions.
    """
    basis = frame.basis
    weights = frame.integration_weights
    mapping = frame.mapping
    elastic = frame.elastic_diag
    viscosity = frame.damping_diag
    joint_k = frame.joint_stiffness
    joint_d = frame.joint_damping
    stiffness = frame.stiffness
    damping = frame.damping_matrix
    i, j = index // stiffness.shape[1], index % stiffness.shape[1]
    k = joint_k[i, j]
    d = joint_d[i, j]
    for segment in range(mapping.shape[0]):
        li = mapping[segment, i]
        lj = mapping[segment, j]
        if li >= 0 and lj >= 0:
            for point in range(weights.shape[1]):
                for row in range(6):
                    b = (
                        basis[segment, point, row, li]
                        * basis[segment, point, row, lj]
                        * weights[segment, point]
                    )
                    k += b * elastic[segment, point, row]
                    d += b * viscosity[segment, point, row]
    stiffness[i, j] = k
    damping[i, j] = d


_KERNELS = tuple(
    make_recorded_kernel(function, _DesignData)
    for function in (
        _sections,
        _scale_sparse,
        _scale_basis,
        _quadrature,
        _inertias,
        _project_passive,
    )
)


@wp.kernel(enable_backward=False)
def _refresh_forward_inputs(
    source: wp.array[_DesignData],
    target: wp.array[_DesignData],
):
    """Refresh physical input bindings and stable lengths for each unique object.

    Args:
        source: Validated current physical leaves, including replacement arrays.
        target: Persistent preparation descriptors with stable output allocations.

    Returns:
        None. Copies lengths in place and updates input descriptors on the device.
    """
    i = wp.tid()
    src, dst = source[i], target[i]
    for s in range(src.length.shape[0]):
        dst.length[s] = src.length[s]
    dst.density = src.density
    dst.cross_section_coefficients = src.cross_section_coefficients
    dst.young_modulus = src.young_modulus
    dst.shear_modulus = src.shear_modulus
    dst.material_damping = src.material_damping
    dst.sectional_inertia = src.sectional_inertia
    dst.tip_inertia = src.tip_inertia
    target[i] = dst
