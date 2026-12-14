# ruff: noqa: I001, UP018
"""Shape-generic Warp kernels for GVS link-cell dynamics.

The kernels keep spatial dimension six, but obtain the number of generalized
coordinates and local strain coordinates from array shapes. Runtime ``while``
loops prevent Warp from expanding work proportional to the number of segments
into the generated CUDA source.
"""

from __future__ import annotations
import warp as wp
from .strain_parameterization import (
    GVSStrainData,
    StrainSample,
    strain_sample,
    strain_column,
    strain_sample_with_derivatives,
    strain_columns_from_derivatives,
)
from soromox.execution.warp.common.se3 import (
    Vec6d,
    _ad_action,
    _adjoint_inverse_action,
    _adjoint_inverse_entry,
    _forward_coefficients,
    _left_action,
    _left_coefficient_x_derivatives,
    _left_coefficients,
    _left_total_derivative_action,
    _translation,
)

wp.set_module_options({"enable_backward": False})
SPATIAL_DIM = 6


@wp.func
def _load_sparse_column(
    values: wp.array2d[wp.float64],
    rows: wp.array2d[wp.int32],
    cell_item: int,
    segment: int,
    column: int,
) -> Vec6d:
    """Load one sparse spatial basis column.

    Args:
        values: Nonzero basis values for every cell and local column.
        rows: Spatial row occupied by each segment-local column.
        cell_item: Flattened segment-cell row in ``values``.
        segment: Segment row in ``rows``.
        column: Padded local basis-column index.

    Returns:
        Six-dimensional column with at most one nonzero entry.
    """
    result = Vec6d()
    row = rows[segment, column]
    if row >= 0:
        result[row] = values[cell_item, column]
    return result


@wp.func
def _dynamic_strain(
    basis_values: wp.array2d[wp.float64],
    basis_rows: wp.array2d[wp.int32],
    reference: wp.array2d[wp.float64],
    coordinates: wp.array2d[wp.float64],
    cell_item: int,
    segment: int,
    coordinate_item: int,
) -> Vec6d:
    """Assemble spatially varying strain at one integration cell endpoint.

    Args:
        basis_values: Nonzero strain-basis values for every cell.
        basis_rows: Spatial row occupied by each segment-local coordinate.
        reference: Reference strains for every flattened cell.
        coordinates: Batched padded segment-local coordinates.
        cell_item: Flattened segment-cell index.
        segment: Segment containing the cell.
        coordinate_item: Flattened environment-segment coordinate row.

    Returns:
        Six-dimensional strain at the selected cell endpoint.
    """
    value = Vec6d(
        reference[cell_item, 0],
        reference[cell_item, 1],
        reference[cell_item, 2],
        reference[cell_item, 3],
        reference[cell_item, 4],
        reference[cell_item, 5],
    )
    for column in range(coordinates.shape[1]):
        coordinate = coordinates[coordinate_item, column]
        row = basis_rows[segment, column]
        if row >= 0:
            value[row] += basis_values[cell_item, column] * coordinate
    return value


@wp.func
def _dynamic_strain_rate(
    basis_values: wp.array2d[wp.float64],
    basis_rows: wp.array2d[wp.int32],
    velocities: wp.array2d[wp.float64],
    cell_item: int,
    segment: int,
    coordinate_item: int,
) -> Vec6d:
    """Assemble spatially varying strain rate at one cell endpoint.

    Args:
        basis_values: Nonzero strain-basis values for every cell.
        basis_rows: Spatial row occupied by each segment-local coordinate.
        velocities: Batched padded segment-local velocities.
        cell_item: Flattened segment-cell index.
        segment: Segment containing the cell.
        coordinate_item: Flattened environment-segment velocity row.

    Returns:
        Six-dimensional strain rate at the selected cell endpoint.
    """
    value = Vec6d()
    for column in range(velocities.shape[1]):
        velocity = velocities[coordinate_item, column]
        row = basis_rows[segment, column]
        if row >= 0:
            value[row] += basis_values[cell_item, column] * velocity
    return value


# Shared helpers for recorded and configuration-dependent cell evaluation.
# A numeric aggregate keeps all intermediate values differentiable in Warp.
# User structs containing scalar/vector fields do not carry adjoints across calls.
_XI1 = wp.constant(0)
_XI2 = wp.constant(1)
_XID1 = wp.constant(2)
_XID2 = wp.constant(3)
_MAGNUS = wp.constant(4)
_MAGNUS_DOT = wp.constant(5)
_LENGTH = wp.constant(6)
_WIDTH = wp.constant(7)
_ALPHA = wp.constant(8)
_COMMUTATOR = wp.constant(9)
_ANGLE_SQ = wp.constant(10)
_LEFT_COEFFICIENTS = wp.constant(11)
_OMEGA = wp.constant(12)
_EXP_COEFFICIENTS = wp.constant(13)
_TRANSLATION = wp.constant(14)
_ORDER_ZERO = wp.constant(15)
CellKinematics = wp.types.matrix(shape=(16, 6), dtype=wp.float64)


@wp.func
def cell_kinematics_from_samples(
    xi1: Vec6d,
    xid1: Vec6d,
    xi2: Vec6d,
    xid2: Vec6d,
    length: wp.float64,
    width: wp.float64,
    order_zero: int,
) -> CellKinematics:
    """Shared Magnus/exponential algebra for sampled strains and their rates.

    Args:
        xi1: Physical strain at the first Magnus node.
        xid1: Strain rate at the first Magnus node.
        xi2: Physical strain at the second Magnus node.
        xid2: Strain rate at the second Magnus node.
        length: Physical reference link length in metres.
        width: Normalized cell width along the reference link.
        order_zero: Whether constant strain permits the commutator-free cell shortcut.

    Returns:
        Prepared native cell geometry, tangent coefficients, and velocity operands.
    """
    alpha = length * width * wp.float64(0.5)
    commutator_coefficient = (
        wp.sqrt(wp.float64(3.0)) * length * length * width * width / wp.float64(12.0)
    )
    magnus = length * width * xi1
    magnus_dot = length * width * xid1
    if order_zero == 0:
        magnus = alpha * (xi1 + xi2) + commutator_coefficient * _ad_action(xi1, xi2)
        magnus_dot = alpha * (xid1 + xid2) + commutator_coefficient * (
            _ad_action(xid1, xi2) + _ad_action(xi1, xid2)
        )
    angle_sq = magnus[0] * magnus[0] + magnus[1] * magnus[1] + magnus[2] * magnus[2]
    coefficients = _left_coefficients(angle_sq)
    omega = wp.vec3d(magnus[0], magnus[1], magnus[2])
    linear = wp.vec3d(magnus[3], magnus[4], magnus[5])
    exponential_coefficients = _forward_coefficients(angle_sq)
    translation = _translation(omega, linear, exponential_coefficients)
    result = CellKinematics()
    result[_XI1] = xi1
    result[_XI2] = xi2
    result[_XID1] = xid1
    result[_XID2] = xid2
    result[_MAGNUS] = magnus
    result[_MAGNUS_DOT] = magnus_dot
    result[_LENGTH, 0] = wp.float64(length)
    result[_WIDTH, 0] = wp.float64(width)
    result[_ALPHA, 0] = wp.float64(alpha)
    result[_COMMUTATOR, 0] = wp.float64(commutator_coefficient)
    result[_ANGLE_SQ, 0] = wp.float64(angle_sq)
    result[_LEFT_COEFFICIENTS, 0] = coefficients[0]
    result[_LEFT_COEFFICIENTS, 1] = coefficients[1]
    result[_LEFT_COEFFICIENTS, 2] = coefficients[2]
    result[_LEFT_COEFFICIENTS, 3] = coefficients[3]
    result[_OMEGA, 0] = omega[0]
    result[_OMEGA, 1] = omega[1]
    result[_OMEGA, 2] = omega[2]
    result[_EXP_COEFFICIENTS, 0] = exponential_coefficients[0]
    result[_EXP_COEFFICIENTS, 1] = exponential_coefficients[1]
    result[_EXP_COEFFICIENTS, 2] = exponential_coefficients[2]
    result[_TRANSLATION, 0] = translation[0]
    result[_TRANSLATION, 1] = translation[1]
    result[_TRANSLATION, 2] = translation[2]
    result[_ORDER_ZERO, 0] = wp.float64(order_zero)
    return result


@wp.func
def evaluate_cell_kinematics(
    q_link: wp.array2d[wp.float64],
    v_link: wp.array2d[wp.float64],
    basis_z1: wp.array2d[wp.float64],
    basis_z2: wp.array2d[wp.float64],
    basis_rows: wp.array2d[wp.int32],
    reference_z1: wp.array2d[wp.float64],
    reference_z2: wp.array2d[wp.float64],
    segment_lengths: wp.array[wp.float64],
    cell_widths: wp.array[wp.float64],
    order_zero: wp.array[wp.int32],
    cell_item: int,
    segment: int,
    coordinate_item: int,
) -> CellKinematics:
    """Compute shared Magnus, exponential and velocity coefficients for one cell.

    Args:
        q_link: Padded segment-local coordinates, indexed by flattened
            environment/segment row.
        v_link: Velocities with the same row and local-column layout as q_link.
        basis_z1: Sparse basis values at first cell endpoints, shaped (cells, local
            columns).
        basis_z2: Sparse basis values at second cell endpoints in the same layout.
        basis_rows: Spatial row per segment/local column; negative entries denote
            padding.
        reference_z1: First-endpoint reference strains (cells, 6).
        reference_z2: Second-endpoint reference strains (cells, 6).
        segment_lengths: Physical segment lengths [m].
        cell_widths: Normalized cell widths, indexed by flattened cell.
        order_zero: One-element INT32 flag enabling constant-strain integration.
        cell_item: Flattened segment/cell index.
        segment: Segment index for lengths and basis row mappings.
        coordinate_item: Flattened environment/segment row in local state arrays.

    Returns:
        result (CellKinematics): CellKinematics value containing the local Lie terms; output
            arrays are not modified.
    """
    xi1 = _dynamic_strain(
        basis_z1, basis_rows, reference_z1, q_link, cell_item, segment, coordinate_item
    )
    xid1 = _dynamic_strain_rate(
        basis_z1, basis_rows, v_link, cell_item, segment, coordinate_item
    )
    xi2, xid2 = xi1, xid1
    if order_zero[0] == 0:
        xi2 = _dynamic_strain(
            basis_z2,
            basis_rows,
            reference_z2,
            q_link,
            cell_item,
            segment,
            coordinate_item,
        )
        xid2 = _dynamic_strain_rate(
            basis_z2, basis_rows, v_link, cell_item, segment, coordinate_item
        )
    return cell_kinematics_from_samples(
        xi1,
        xid1,
        xi2,
        xid2,
        segment_lengths[segment],
        cell_widths[cell_item],
        order_zero[0],
    )


@wp.func
def cell_adjoint_entry(state: CellKinematics, row: int, column: int) -> wp.float64:
    """Read one inverse-adjoint entry from shared cell kinematics.

    Args:
        state: CellKinematics computed for the selected cell.
        row: Spatial output row in [0, 6).
        column: Spatial input column in [0, 6).

    Returns:
        result (wp.float64): Scalar entry of the cell's inverse motion adjoint.
    """
    return _adjoint_inverse_entry(
        wp.vec3d(state[_OMEGA, 0], state[_OMEGA, 1], state[_OMEGA, 2]),
        wp.vec3d(
            state[_TRANSLATION, 0], state[_TRANSLATION, 1], state[_TRANSLATION, 2]
        ),
        state[_ANGLE_SQ, 0],
        wp.vec3d(
            state[_EXP_COEFFICIENTS, 0],
            state[_EXP_COEFFICIENTS, 1],
            state[_EXP_COEFFICIENTS, 2],
        ),
        row,
        column,
    )


@wp.func
def cell_tangent_column(
    state: CellKinematics,
    basis_z1: wp.array2d[wp.float64],
    basis_z2: wp.array2d[wp.float64],
    basis_rows: wp.array2d[wp.int32],
    cell_item: int,
    segment: int,
    local_column: int,
) -> Vec6d:
    """Map a sparse strain-basis column through the cell exponential.

    Args:
        state: Shared CellKinematics value.
        basis_z1: Sparse basis values at first cell endpoints, shaped (cells, local
            columns).
        basis_z2: Sparse basis values at second cell endpoints in the same layout.
        basis_rows: Spatial row per segment/local column; negative entries denote
            padding.
        cell_item: Flattened segment/cell index.
        segment: Segment index for lengths and basis row mappings.
        local_column: Padded segment-local basis column.

    Returns:
        result (Vec6d): Six-vector tangent column in angular-linear order.
    """
    basis1 = _load_sparse_column(basis_z1, basis_rows, cell_item, segment, local_column)
    magnus_basis = state[_LENGTH, 0] * state[_WIDTH, 0] * basis1
    if state[_ORDER_ZERO, 0] == 0:
        basis2 = _load_sparse_column(
            basis_z2, basis_rows, cell_item, segment, local_column
        )
        magnus_basis = state[_ALPHA, 0] * (basis1 + basis2) + state[_COMMUTATOR, 0] * (
            _ad_action(state[_XI1], basis2) - _ad_action(state[_XI2], basis1)
        )
    return _left_action(
        state[_MAGNUS],
        magnus_basis,
        wp.vec4d(
            state[_LEFT_COEFFICIENTS, 0],
            state[_LEFT_COEFFICIENTS, 1],
            state[_LEFT_COEFFICIENTS, 2],
            state[_LEFT_COEFFICIENTS, 3],
        ),
    )


@wp.func
def cell_velocity_from_bias(state: CellKinematics, magnus_basis_dot_v: Vec6d):
    """Tangent velocity and bias for either fixed or configuration-dependent fields.

    Args:
        state: Prepared cell Lie operators and tangent-map coefficients.
        magnus_basis_dot_v: Integrated-twist acceleration bias contracted with the
            local rates.

    Returns:
        Link strain velocity, cell spatial velocity, and contracted acceleration bias.
    """
    link = _left_action(
        state[_MAGNUS],
        state[_MAGNUS_DOT],
        wp.vec4d(
            state[_LEFT_COEFFICIENTS, 0],
            state[_LEFT_COEFFICIENTS, 1],
            state[_LEFT_COEFFICIENTS, 2],
            state[_LEFT_COEFFICIENTS, 3],
        ),
    )
    step = _adjoint_inverse_action(
        wp.vec3d(state[_OMEGA, 0], state[_OMEGA, 1], state[_OMEGA, 2]),
        wp.vec3d(
            state[_TRANSLATION, 0], state[_TRANSLATION, 1], state[_TRANSLATION, 2]
        ),
        state[_ANGLE_SQ, 0],
        wp.vec3d(
            state[_EXP_COEFFICIENTS, 0],
            state[_EXP_COEFFICIENTS, 1],
            state[_EXP_COEFFICIENTS, 2],
        ),
        link,
    )
    angle_sq_dot = wp.float64(2.0) * (
        state[_MAGNUS][0] * state[_MAGNUS_DOT][0]
        + state[_MAGNUS][1] * state[_MAGNUS_DOT][1]
        + state[_MAGNUS][2] * state[_MAGNUS_DOT][2]
    )
    derivative = _left_total_derivative_action(
        state[_MAGNUS],
        state[_MAGNUS_DOT],
        state[_MAGNUS_DOT],
        magnus_basis_dot_v,
        wp.vec4d(
            state[_LEFT_COEFFICIENTS, 0],
            state[_LEFT_COEFFICIENTS, 1],
            state[_LEFT_COEFFICIENTS, 2],
            state[_LEFT_COEFFICIENTS, 3],
        ),
        _left_coefficient_x_derivatives(state[_ANGLE_SQ, 0]) * angle_sq_dot,
    )
    return link, step, derivative


@wp.func
def cell_velocity_terms(state: CellKinematics):
    """Compute the shared relative velocity and convective tangent terms.

    Args:
        state: CellKinematics containing strain values and rates at cell endpoints.

    Returns:
        result (tuple[Vec6d, Vec6d, Vec6d]): Tuple (link_velocity, step_velocity,
            tangent_dot_v) of spatial six-vectors. The step velocity is transported
            by the cell inverse adjoint; the last term is the time derivative of the
            tangent acting on velocity.
    """
    magnus_basis_dot_v = Vec6d()
    if state[_ORDER_ZERO, 0] == 0:
        magnus_basis_dot_v = (
            wp.float64(2.0)
            * state[_COMMUTATOR, 0]
            * _ad_action(state[_XID1], state[_XID2])
        )
    return cell_velocity_from_bias(state, magnus_basis_dot_v)


@wp.struct
class GVSCellTermsData:
    """GVS link state, strain bases and cell Lie-operator buffers for a compatible batch.

    Array fields are non-owning views; the caller must retain their allocations
    for every launch and captured graph. Homogeneous kernels receive this struct
    directly with batched fields spanning E worlds and shared structural fields.
    Packed kernels select it from a device array with E = 1 per descriptor; each
    descriptor may have its own structural dimensions and parameter values.

    Attributes:
        q_link: Batched padded segment-local coordinates.
        v_link: Batched padded segment-local velocities.
        basis_z1: Sparse basis values at the first Magnus node.
        basis_z2: Sparse basis values at the second Magnus node.
        basis_rows: Spatial row occupied by each sparse basis column.
        reference_z1: Reference strains at first Magnus nodes.
        reference_z2: Reference strains at second Magnus nodes.
        segment_lengths: Physical segment lengths.
        cell_widths: Normalized integration-cell widths.
        num_cells: One-entry array containing cells per segment.
        order_zero: One-entry flag selecting the constant-strain shortcut.
        adjoint: Caller-owned flattened cell-adjoint output.
        tangent_local: Caller-owned flattened local-tangent output.
        link_velocity: Caller-owned flattened link-velocity output.
        step_velocity: Caller-owned flattened step-velocity output.
        tangent_velocity_dot: Caller-owned tangent-derivative action output.
    """

    strain: GVSStrainData
    q_link: wp.array2d[wp.float64]
    v_link: wp.array2d[wp.float64]
    basis_z1: wp.array2d[wp.float64]
    basis_z2: wp.array2d[wp.float64]
    basis_rows: wp.array2d[wp.int32]
    reference_z1: wp.array2d[wp.float64]
    reference_z2: wp.array2d[wp.float64]
    segment_lengths: wp.array[wp.float64]
    cell_widths: wp.array[wp.float64]
    num_cells: wp.array[wp.int32]
    order_zero: wp.array[wp.int32]
    adjoint: wp.array2d[wp.float64]
    tangent_local: wp.array2d[wp.float64]
    link_velocity: wp.array2d[wp.float64]
    step_velocity: wp.array2d[wp.float64]
    tangent_velocity_dot: wp.array2d[wp.float64]


@wp.func
def _write_cell_adjoint_column(
    data: GVSCellTermsData, item: int, column: int, state: CellKinematics
):
    """Write one column of the inverse motion adjoint for a cell.

    Args:
        data: Cell inputs, operator arrays and velocity buffers.
        item: Flattened environment, segment and cell index.
        column: Column of the local operator to evaluate.
        state: Kinematic quantities evaluated at the cell's two Magnus nodes.

    Returns:
        None. Updates the selected column in the stacked adjoint array.
    """
    # Warp reserves the name 'adjoint' in generated reverse code.
    adjoint_array = data.adjoint
    for row in range(SPATIAL_DIM):
        adjoint_array[item * SPATIAL_DIM + row, column] = cell_adjoint_entry(
            state, row, column
        )


@wp.func
def _write_cell_motion(
    data: GVSCellTermsData, item: int, link: Vec6d, step: Vec6d, derivative: Vec6d
):
    """Store the link velocity, step velocity and tangent derivative for one cell.

    Args:
        data: Cell inputs, operator arrays and velocity buffers.
        item: Flattened environment, segment and cell index.
        link: Spatial velocity of the link.
        step: Velocity contributed by the cell increment.
        derivative: Time derivative of the tangent map applied to the velocity.

    Returns:
        None. Writes all six components of each motion term.
    """
    for row in range(SPATIAL_DIM):
        data.link_velocity[item * SPATIAL_DIM + row, 0] = link[row]
        data.step_velocity[item * SPATIAL_DIM + row, 0] = step[row]
        data.tangent_velocity_dot[item * SPATIAL_DIM + row, 0] = derivative[row]


@wp.func
def _prepare_affine_cell(data: GVSCellTermsData, item: int):
    """Evaluate the fixed basis at a cell using the selected world's coordinates.

    Args:
        data: Cell inputs, operator arrays and velocity buffers.
        item: Flattened environment, segment and cell index.

    Returns:
        Cell and segment indices and the evaluated cell kinematics.
    """
    coordinate = item // data.num_cells[0]
    segment = coordinate % data.segment_lengths.shape[0]
    cell = item % (data.segment_lengths.shape[0] * data.num_cells[0])
    state = evaluate_cell_kinematics(
        data.q_link,
        data.v_link,
        data.basis_z1,
        data.basis_z2,
        data.basis_rows,
        data.reference_z1,
        data.reference_z2,
        data.segment_lengths,
        data.cell_widths,
        data.order_zero,
        cell,
        segment,
        coordinate,
    )
    return cell, segment, state


@wp.func
def _write_affine_cell_column(
    data: GVSCellTermsData,
    item: int,
    column: int,
    cell: int,
    segment: int,
    state: CellKinematics,
):
    """Write a fixed basis column. The first column also computes the cell motion.

    Args:
        data: Cell inputs, operator arrays and velocity buffers.
        item: Flattened environment, segment and cell index.
        column: Column of the local operator to evaluate.
        cell: Cell index within the rod's flattened basis samples.
        segment: Segment containing this cell.
        state: Kinematic quantities evaluated at the cell's two Magnus nodes.

    Returns:
        None. Writes the applicable operator columns and, for column zero, motion terms.
    """
    if column < SPATIAL_DIM:
        _write_cell_adjoint_column(data, item, column, state)
    if column < data.q_link.shape[1]:
        tangent = cell_tangent_column(
            state, data.basis_z1, data.basis_z2, data.basis_rows, cell, segment, column
        )
        for row in range(SPATIAL_DIM):
            data.tangent_local[item * SPATIAL_DIM + row, column] = tangent[row]
    if column == 0:
        link, step, derivative = cell_velocity_terms(state)
        _write_cell_motion(data, item, link, step, derivative)


@wp.func
def cell_terms_at(data: GVSCellTermsData, item: int, lane: int, lanes: int):
    """Compute fixed basis operators once per thread and distribute the columns.

    Args:
        data: Cell inputs and output arrays.
        item: Flattened environment, segment and cell index.
        lane: First column assigned to the thread.
        lanes: Number of threads working on this cell.

    Returns:
        None. Populates the cell adjoint, tangent and velocity buffers.
    """
    cell, segment, state = _prepare_affine_cell(data, item)
    for column in range(lane, wp.max(SPATIAL_DIM, data.q_link.shape[1]), lanes):
        _write_affine_cell_column(data, item, column, cell, segment, state)


@wp.func
def _parameterized_cell_geometry(data: GVSCellTermsData, item: int):
    """Resolve one cell and its two normalized Magnus sampling coordinates.

    Args:
        data: Native operand structure containing inputs, workspace, and output
            references.
        item: Flattened simulation/segment/cell work-item index.

    Returns:
        Local item, segment, coordinate row, physical length, normalized width, and two
        node abscissae.
    """
    cells = data.reference_z1.shape[0] // data.segment_lengths.shape[0]
    local_item = item % data.reference_z1.shape[0]
    segment = local_item // cells
    environment = item // data.reference_z1.shape[0]
    coordinate = environment * data.segment_lengths.shape[0] + segment
    length, width = data.segment_lengths[segment], data.cell_widths[local_item]
    start = data.strain.starts[segment, local_item % cells]
    z1 = start + (wp.float64(0.5) - wp.sqrt(wp.float64(3.0)) / wp.float64(6.0)) * width
    z2 = start + (wp.float64(0.5) + wp.sqrt(wp.float64(3.0)) / wp.float64(6.0)) * width
    return local_item, segment, coordinate, length, width, z1, z2


@wp.func
def _complete_parameterized_cell(
    data: GVSCellTermsData,
    local_item: int,
    first: StrainSample,
    second: StrainSample,
    length: wp.float64,
    width: wp.float64,
):
    """Add reference strain and construct the common SE(3) cell operators.

    Args:
        data: Native operand structure containing inputs, workspace, and output
            references.
        local_item: Work-item index within the current model layout.
        first: Strain value, velocity, and acceleration-bias sample at the first node.
        second: Strain value, velocity, and acceleration-bias sample at the second node.
        length: Physical reference link length in metres.
        width: Normalized cell width along the reference link.

    Returns:
        The two completed physical strain-motion samples and prepared cell state.
    """
    for row in range(6):
        first[0, row] += data.reference_z1[local_item, row]
        second[0, row] += data.reference_z2[local_item, row]
    state = cell_kinematics_from_samples(
        first[0], first[1], second[0], second[1], length, width, 0
    )
    return first, second, state


@wp.func
def _prepare_parameterized_cell(data: GVSCellTermsData, item: int):
    """Sample strain motion and prepare the shared SE(3) cell operators.

    Args:
        data: Native operand structure containing inputs, workspace, and output
            references.
        item: Flattened simulation/segment/cell work-item index.

    Returns:
        Segment and coordinate indices, length, node abscissae, two samples, and
        prepared cell state.
    """
    local_item, segment, coordinate, length, width, z1, z2 = (
        _parameterized_cell_geometry(data, item)
    )
    first = strain_sample(
        data.strain, segment, z1, data.q_link, data.v_link, coordinate, length
    )
    second = strain_sample(
        data.strain, segment, z2, data.q_link, data.v_link, coordinate, length
    )
    first, second, state = _complete_parameterized_cell(
        data, local_item, first, second, length, width
    )
    return segment, coordinate, length, z1, z2, first, second, state


@wp.func
def _project_parameterized_cell_tangent(
    g1: Vec6d,
    g2: Vec6d,
    xi1: Vec6d,
    xi2: Vec6d,
    magnus: Vec6d,
    alpha: wp.float64,
    commutator: wp.float64,
    coefficients: wp.vec4d,
) -> Vec6d:
    """Apply the common Magnus and exponential tangent to two strain columns.

    Args:
        g1: Strain-coordinate Jacobian column at the first Magnus node.
        g2: Strain-coordinate Jacobian column at the second Magnus node.
        xi1: Physical strain at the first Magnus node.
        xi2: Physical strain at the second Magnus node.
        magnus: Integrated cell twist in angular-first order.
        alpha: Half of the physical cell length.
        commutator: Two-point Magnus commutator coefficient.
        coefficients: Four coefficients of the SE(3) left tangent map.

    Returns:
        One cell motion-subspace column in the tangent-map frame.
    """
    basis = alpha * (g1 + g2) + commutator * (_ad_action(xi1, g2) - _ad_action(xi2, g1))
    return _left_action(magnus, basis, coefficients)


@wp.func
def _parameterized_cell_tangent(
    data: GVSCellTermsData,
    segment: int,
    coordinate: int,
    column: int,
    length: wp.float64,
    z1: wp.float64,
    z2: wp.float64,
    xi1: Vec6d,
    xi2: Vec6d,
    magnus: Vec6d,
    alpha: wp.float64,
    commutator: wp.float64,
    coefficients: wp.vec4d,
) -> Vec6d:
    """Project one strain Jacobian column through the prepared Magnus step.

    Args:
        data: Native operand structure containing inputs, workspace, and output
            references.
        segment: Segment index or resolved segment parameters for this operation.
        coordinate: Row index of the local state buffer.
        column: Local generalized-coordinate column assigned to this thread.
        length: Physical reference link length in metres.
        z1: First normalized Magnus-node abscissa.
        z2: Second normalized Magnus-node abscissa.
        xi1: Physical strain at the first Magnus node.
        xi2: Physical strain at the second Magnus node.
        magnus: Integrated cell twist in angular-first order.
        alpha: Half of the physical cell length.
        commutator: Two-point Magnus commutator coefficient.
        coefficients: Four coefficients of the SE(3) left tangent map.

    Returns:
        One cell tangent column assembled from both strain-coordinate samples.
    """
    g1 = strain_column(
        data.strain, segment, z1, data.q_link, coordinate, column, length
    )
    g2 = strain_column(
        data.strain, segment, z2, data.q_link, coordinate, column, length
    )
    return _project_parameterized_cell_tangent(
        g1, g2, xi1, xi2, magnus, alpha, commutator, coefficients
    )


@wp.func
def _write_parameterized_cell_motion(
    data: GVSCellTermsData,
    item: int,
    first: StrainSample,
    second: StrainSample,
    state: CellKinematics,
):
    """Write cell velocity and acceleration bias once per cell.

    Args:
        data: Native operand structure containing inputs, workspace, and output
            references.
        item: Flattened simulation/segment/cell work-item index.
        first: Strain value, velocity, and acceleration-bias sample at the first node.
        second: Strain value, velocity, and acceleration-bias sample at the second node.
        state: Prepared cell Lie operators and tangent-map coefficients.

    Returns:
        None. Writes the results into the caller-owned native output arrays.
    """
    bias = state[_ALPHA, 0] * (first[2] + second[2]) + state[_COMMUTATOR, 0] * (
        _ad_action(first[2], second[0])
        + wp.float64(2.0) * _ad_action(first[1], second[1])
        + _ad_action(first[0], second[2])
    )
    link, step, derivative = cell_velocity_from_bias(state, bias)
    _write_cell_motion(data, item, link, step, derivative)


@wp.func
def _write_parameterized_cell_column(
    data: GVSCellTermsData,
    item: int,
    column: int,
    segment: int,
    coordinate: int,
    length: wp.float64,
    z1: wp.float64,
    z2: wp.float64,
    first: StrainSample,
    second: StrainSample,
    state: CellKinematics,
):
    """Project one column using already prepared samples and cell operators.

    Args:
        data: Native operand structure containing inputs, workspace, and output
            references.
        item: Flattened simulation/segment/cell work-item index.
        column: Local generalized-coordinate column assigned to this thread.
        segment: Segment index or resolved segment parameters for this operation.
        coordinate: Row index of the local state buffer.
        length: Physical reference link length in metres.
        z1: First normalized Magnus-node abscissa.
        z2: Second normalized Magnus-node abscissa.
        first: Strain value, velocity, and acceleration-bias sample at the first node.
        second: Strain value, velocity, and acceleration-bias sample at the second node.
        state: Prepared cell Lie operators and tangent-map coefficients.

    Returns:
        None. Writes the results into the caller-owned native output arrays.
    """
    if column < 6:
        _write_cell_adjoint_column(data, item, column, state)
    if column < data.q_link.shape[1]:
        tangent = _parameterized_cell_tangent(
            data,
            segment,
            coordinate,
            column,
            length,
            z1,
            z2,
            first[0],
            second[0],
            state[_MAGNUS],
            state[_ALPHA, 0],
            state[_COMMUTATOR, 0],
            wp.vec4d(
                state[_LEFT_COEFFICIENTS, 0],
                state[_LEFT_COEFFICIENTS, 1],
                state[_LEFT_COEFFICIENTS, 2],
                state[_LEFT_COEFFICIENTS, 3],
            ),
        )
        for row in range(6):
            data.tangent_local[item * 6 + row, column] = tangent[row]
    if column == 0:
        _write_parameterized_cell_motion(data, item, first, second, state)


@wp.func
def parameterized_cell_column(data: GVSCellTermsData, item: int, column: int):
    """Column-parallel cell evaluation for CUDA and recorded differentiation.

    Args:
        data: Native operand structure containing inputs, workspace, and output
            references.
        item: Flattened simulation/segment/cell work-item index.
        column: Local generalized-coordinate column assigned to this thread.

    Returns:
        None. Writes the results into the caller-owned native output arrays.
    """
    segment, coordinate, length, z1, z2, first, second, state = (
        _prepare_parameterized_cell(data, item)
    )
    _write_parameterized_cell_column(
        data, item, column, segment, coordinate, length, z1, z2, first, second, state
    )


# Compile the affine kernels independently: compiling them alongside the general
# samplers changes CPU optimizer decisions and slows batched linear evaluation.
# Both kernels still call the shared cell functions above.
@wp.kernel(enable_backward=False, module="unique")
def homogeneous_cell_terms_kernel(data: GVSCellTermsData):
    """Compute Lie operators for a homogeneous batch of cells.

    All worlds use the same structural dimensions and coordinate layout. Dimensions:
    E = worlds, S = segments, C = cells per segment.

    Shared across worlds: ``basis_z1``, ``basis_z2``, ``basis_rows``,
    ``reference_z1``, ``reference_z2``, ``segment_lengths``, ``cell_widths``,
    ``num_cells``, ``order_zero``.

    State, computed operator, workspace and output arrays carry the world axis,
    either explicitly or flattened as documented by the struct. Values may differ by
    world.

    Launch with ``dim=E*S*C``: one thread per flattened world/segment/cell index.

    Args:
        data: Shared GVSCellTermsData layout referencing the complete homogeneous
            batch (E worlds). See the struct for field shapes and ownership.

    Returns:
        None. All results are written to the caller-owned output arrays.
    """
    work_item = wp.tid()
    cell_terms_at(data, work_item, 0, 1)


@wp.kernel(enable_backward=False, module="unique")
def homogeneous_cooperative_cell_terms_kernel(data: GVSCellTermsData):
    """Compute homogeneous cell operators with two CUDA threads per cell.

    All worlds use the same structural dimensions and coordinate layout. Dimensions:
    E = worlds, S = segments, C = cells per segment.

    Shared across worlds: ``basis_z1``, ``basis_z2``, ``basis_rows``,
    ``reference_z1``, ``reference_z2``, ``segment_lengths``, ``cell_widths``,
    ``num_cells``, ``order_zero``.

    State, computed operator, workspace and output arrays carry the world axis,
    either explicitly or flattened as documented by the struct. Values may differ by
    world.

    Launch with ``dim=2*E*S*C`` and ``block_dim=128``. Adjacent thread pairs handle
    one flattened world/segment/cell index.

    Launch a one-dimensional grid of twice the number of cells. Threads
    share independent adjoint and tangent columns; no block barrier is required.

    Args:
        data: Shared GVSCellTermsData layout referencing the complete homogeneous
            batch (E worlds). See the struct for field shapes and ownership.

    Returns:
        None. All results are written to the caller-owned output arrays.
    """
    item = wp.tid()
    cell_terms_at(data, item // 2, item % 2, 2)


@wp.kernel(enable_backward=False)
def packed_cell_terms_kernel(
    world_data: wp.array[GVSCellTermsData], work_items: wp.array[wp.vec3i]
):
    """Compute general cell-local Lie data for one batched cell work item using packed world data.

    Each selected descriptor contains one world (E = 1). Structure and numerical
    model parameters may differ between worlds. Descriptors may share allocations
    when their values match.

    Launch with ``dim=len(work_items)``; each thread handles one work item.

    Args:
        world_data: Device array of per-world data views, including caller-owned
            outputs and workspaces. Keep every referenced allocation alive.
        work_items: INT32 triples ``(world_index, local_index, 0)``. The local
            index is local cell. The third component is reserved.

    Returns:
        None. All results are written to the caller-owned output arrays.
    """
    item = wp.tid()
    entry = work_items[item]
    data = world_data[entry[0]]
    if data.strain.kinds.shape[0] > 0:
        for column in range(0, wp.max(6, data.q_link.shape[1]), 1):
            parameterized_cell_column(data, entry[1], column)
    else:
        cell_terms_at(data, entry[1], 0, 1)


@wp.kernel(enable_backward=False)
def packed_cooperative_cell_terms_kernel(
    world_data: wp.array[GVSCellTermsData], work_items: wp.array[wp.vec3i]
):
    """Compute general cell-local Lie data for one batched cell work item using packed world data.

    Each selected descriptor contains one world (E = 1). Structure and numerical
    model parameters may differ between worlds. Descriptors may share allocations
    when their values match.

    Launch with ``dim=(len(work_items), 2)`` and ``block_dim=128``.
    Two threads share each cell without a block barrier.

    Args:
        world_data: Device array of per-world data views, including caller-owned
            outputs and workspaces. Keep every referenced allocation alive.
        work_items: INT32 triples ``(world_index, local_index, 0)``. The local
            index is local cell. The third component is reserved.

    Returns:
        None. All results are written to the caller-owned output arrays.
    """
    item, lane = wp.tid()
    entry = work_items[item]
    data = world_data[entry[0]]
    if data.strain.kinds.shape[0] > 0:
        for column in range(lane, wp.max(6, data.q_link.shape[1]), 2):
            parameterized_cell_column(data, entry[1], column)
    else:
        cell_terms_at(data, entry[1], lane, 2)


def launch_homogeneous_cell_terms(
    q_link: wp.array2d[wp.float64],
    v_link: wp.array2d[wp.float64],
    basis_z1: wp.array2d[wp.float64],
    basis_z2: wp.array2d[wp.float64],
    basis_rows: wp.array2d[wp.int32],
    reference_z1: wp.array2d[wp.float64],
    reference_z2: wp.array2d[wp.float64],
    segment_lengths: wp.array[wp.float64],
    cell_widths: wp.array[wp.float64],
    num_cells: wp.array[wp.int32],
    order_zero: wp.array[wp.int32],
    adjoint: wp.array2d[wp.float64],
    tangent_local: wp.array2d[wp.float64],
    link_velocity: wp.array2d[wp.float64],
    step_velocity: wp.array2d[wp.float64],
    tangent_velocity_dot: wp.array2d[wp.float64],
):
    """Launch parallel GVS link-cell Lie-operator evaluation in a homogeneous batch.

    All worlds use the same structural dimensions and coordinate layout.

    Shared across worlds: ``basis_z1``, ``basis_z2``, ``basis_rows``,
    ``reference_z1``, ``reference_z2``, ``segment_lengths``, ``cell_widths``,
    ``num_cells``, ``order_zero``.

    State, computed operator, workspace and output arrays carry the world axis,
    either explicitly or flattened as documented in Args. Their values may differ by
    world.

    The launcher derives its work grid from these common dimensions and enqueues the
    homogeneous kernels on the current Warp stream.

    Args:
        q_link: Padded FP64 link coordinates with shape
            ``(batch_size * num_segments, max_dof)``.
        v_link: Padded link velocities with the same shape as ``q_link``.
        basis_z1: Sparse basis values at the first Magnus node.
        basis_z2: Sparse basis values at the second Magnus node.
        basis_rows: Spatial row index for each sparse local basis column.
        reference_z1: Reference strains at first Magnus nodes.
        reference_z2: Reference strains at second Magnus nodes.
        segment_lengths: FP64 length of every segment.
        cell_widths: Flattened width of every integration cell.
        num_cells: One-entry INT32 array containing cells per segment.
        order_zero: Reserved one-entry INT32 array used by the shape-generic
            JAX/Warp call contract.
        adjoint: Preallocated flattened cell-adjoint output.
        tangent_local: Preallocated flattened local-tangent output.
        link_velocity: Preallocated flattened link-velocity output.
        step_velocity: Preallocated flattened cell-step velocity output.
        tangent_velocity_dot: Preallocated flattened tangent derivative action.

    Returns:
        None. Outputs are written in place.
    """
    work_items = q_link.shape[0] * reference_z1.shape[0] // segment_lengths.shape[0]
    cooperative = q_link.device.is_cuda
    data = GVSCellTermsData()
    data.q_link = q_link
    data.v_link = v_link
    data.basis_z1 = basis_z1
    data.basis_z2 = basis_z2
    data.basis_rows = basis_rows
    data.reference_z1 = reference_z1
    data.reference_z2 = reference_z2
    data.segment_lengths = segment_lengths
    data.cell_widths = cell_widths
    data.num_cells = num_cells
    data.order_zero = order_zero
    data.adjoint = adjoint
    data.tangent_local = tangent_local
    data.link_velocity = link_velocity
    data.step_velocity = step_velocity
    data.tangent_velocity_dot = tangent_velocity_dot
    wp.launch(
        homogeneous_cooperative_cell_terms_kernel
        if cooperative
        else homogeneous_cell_terms_kernel,
        dim=work_items * 2 if cooperative else work_items,
        inputs=[data],
        block_dim=128,
    )


scalable_cell_terms = wp.jax_callable(launch_homogeneous_cell_terms, num_outputs=5)
__all__ = ["homogeneous_cell_terms_kernel", "launch_homogeneous_cell_terms"]


__all__ += [
    "homogeneous_cooperative_cell_terms_kernel",
    "GVSCellTermsData",
    "packed_cell_terms_kernel",
    "packed_cooperative_cell_terms_kernel",
]


@wp.kernel(enable_backward=False)
def homogeneous_parameterized_cell_terms_kernel(data: GVSCellTermsData):
    """Evaluate homogeneous parameterized cell terms kernel into caller-owned buffers.

    Args:
        data: Native operand structure containing inputs, workspace, and output
            references.

    Returns:
        None. Writes the results into the caller-owned native output arrays.
    """
    item, column = wp.tid()
    parameterized_cell_column(data, item, column)


@wp.func
def parameterized_cell_terms_at(data: GVSCellTermsData, item: int):
    """Reuse the two strain samples and cell operators across all CPU columns.

    Args:
        data: Cell inputs and output arrays.
        item: Flattened environment, segment and cell index.

    Returns:
        None. Populates the cell adjoint, tangent and velocity buffers.
    """
    segment, coordinate, length, z1, z2, first, second, state = (
        _prepare_parameterized_cell(data, item)
    )
    _write_parameterized_cell_motion(data, item, first, second, state)
    tangent_array = data.tangent_local
    for column in range(SPATIAL_DIM):
        _write_cell_adjoint_column(data, item, column, state)
    for column in range(data.q_link.shape[1]):
        tangent = _parameterized_cell_tangent(
            data,
            segment,
            coordinate,
            column,
            length,
            z1,
            z2,
            first[0],
            second[0],
            state[_MAGNUS],
            state[_ALPHA, 0],
            state[_COMMUTATOR, 0],
            wp.vec4d(
                state[_LEFT_COEFFICIENTS, 0],
                state[_LEFT_COEFFICIENTS, 1],
                state[_LEFT_COEFFICIENTS, 2],
                state[_LEFT_COEFFICIENTS, 3],
            ),
        )
        for row in range(6):
            tangent_array[item * 6 + row, column] = tangent[row]


@wp.kernel(enable_backward=False)
def serial_parameterized_cell_terms_kernel(data: GVSCellTermsData):
    """Evaluate serial parameterized cell terms kernel into caller-owned buffers.

    Args:
        data: Native operand structure containing inputs, workspace, and output
            references.

    Returns:
        None. Writes the results into the caller-owned native output arrays.
    """
    parameterized_cell_terms_at(data, wp.tid())


@wp.struct
class _PreparedParameterizedCell:
    """Per-cell values shared by the CUDA column lanes within one launch."""

    segment: int
    coordinate: int
    length: wp.float64
    z1: wp.float64
    z2: wp.float64
    first: StrainSample
    second: StrainSample
    state: CellKinematics


@wp.func
def _prepare_parameterized_cell_tile(index: int, data: GVSCellTermsData, offset: int):
    """Prepared cell operands packed for cooperative tile sharing.

    Args:
        index: Flattened cell work index.
        data: Native operand structure containing inputs, workspace, and output
            references.
        offset: Scalar offset within the packed cell tile.

    Returns:
        Prepared cell operands packed for cooperative tile sharing.
    """
    item = offset + index
    prepared = _PreparedParameterizedCell()
    if item < data.q_link.shape[0] * data.strain.starts.shape[1]:
        segment, coordinate, length, z1, z2, first, second, state = (
            _prepare_parameterized_cell(data, item)
        )
        prepared.segment = segment
        prepared.coordinate = coordinate
        prepared.length = length
        prepared.z1 = z1
        prepared.z2 = z2
        prepared.first = first
        prepared.second = second
        prepared.state = state
    return prepared


@wp.kernel(enable_backward=False, module="unique")
def cooperative_parameterized_cell_terms_kernel(data: GVSCellTermsData):
    """Prepare four cells once, then project each cell with eight CUDA lanes.

    The register tile evaluates preparation on four lanes. Its collective copy to
    shared memory synchronizes all 32 lanes before column projection. Invalid
    cells in the final block still participate in that copy, but never read or
    write global arrays. Shared values live only for this launch; changing states
    or replaying a graph always recomputes them.

    Args:
        data: Native operand structure containing inputs, workspace, and output
            references.

    Returns:
        None. Writes the results into the caller-owned native output arrays.
    """
    block, lane = wp.tid()
    indices = wp.tile_arange(4, dtype=int)
    prepared = wp.tile_map(_prepare_parameterized_cell_tile, indices, data, block * 4)
    shared = wp.tile_zeros(4, dtype=_PreparedParameterizedCell, storage="shared")
    wp.tile_assign(shared, prepared)
    cell = wp.tile_extract(shared, lane // 8)
    item = block * 4 + lane // 8
    if item < data.q_link.shape[0] * data.strain.starts.shape[1]:
        for column in range(lane % 8, wp.max(6, data.q_link.shape[1]), 8):
            _write_parameterized_cell_column(
                data,
                item,
                column,
                cell.segment,
                cell.coordinate,
                cell.length,
                cell.z1,
                cell.z2,
                cell.first,
                cell.second,
                cell.state,
            )


# Compact projection state: xi1, xi2, Magnus twist, left coefficients,
# exponential coefficients, translation, and scalar cell geometry. Numeric storage
# lets JAX own the temporary buffer for the entire FFI call and CUDA graph replay.
CellProjection = wp.types.matrix(shape=(7, 6), dtype=wp.float64)


@wp.func
def _prepare_parameterized_cell_with_derivatives(
    data: GVSCellTermsData,
    derivative_cache: wp.array3d[wp.float64],
    item: int,
):
    """Evaluate current strain motion and retain its analytical term derivatives.

    Args:
        data: Native operand structure containing inputs, workspace, and output
            references.
        derivative_cache: Caller-owned nodal strain-gradient cache, indexed by cell,
            term, and derivative slot.
        item: Flattened simulation/segment/cell work-item index.

    Returns:
        Segment, length, node abscissae, strain samples, and cell state; term
        derivatives are also cached.
    """
    local_item, segment, coordinate, length, width, z1, z2 = (
        _parameterized_cell_geometry(data, item)
    )
    first = strain_sample_with_derivatives(
        data.strain,
        segment,
        z1,
        data.q_link,
        data.v_link,
        coordinate,
        length,
        derivative_cache,
        item,
        0,
    )
    second = strain_sample_with_derivatives(
        data.strain,
        segment,
        z2,
        data.q_link,
        data.v_link,
        coordinate,
        length,
        derivative_cache,
        item,
        1,
    )
    first, second, state = _complete_parameterized_cell(
        data, local_item, first, second, length, width
    )
    return segment, length, z1, z2, first, second, state


@wp.func
def evaluate_parameterized_cell(
    item: int,
    data: GVSCellTermsData,
    derivative_cache: wp.array3d[wp.float64],
):
    """Reuse strain term derivatives across all columns in one CPU cell launch.

    Args:
        item: Cell index within the supplied arrays.
        data: Native operand structure containing inputs, workspace, and output
            references.
        derivative_cache: Caller-owned nodal strain-gradient cache, indexed by cell,
            term, and derivative slot.

    Returns:
        None. Writes the results into the caller-owned native output arrays.
    """
    segment, length, _, _, first, second, state = (
        _prepare_parameterized_cell_with_derivatives(data, derivative_cache, item)
    )
    _write_parameterized_cell_motion(data, item, first, second, state)
    tangent_array = data.tangent_local
    for column in range(SPATIAL_DIM):
        _write_cell_adjoint_column(data, item, column, state)
    for column in range(data.q_link.shape[1]):
        g1, g2 = strain_columns_from_derivatives(
            data.strain, segment, column, length, derivative_cache, item
        )
        tangent = _project_parameterized_cell_tangent(
            g1,
            g2,
            first[0],
            second[0],
            state[_MAGNUS],
            state[_ALPHA, 0],
            state[_COMMUTATOR, 0],
            wp.vec4d(
                state[_LEFT_COEFFICIENTS, 0],
                state[_LEFT_COEFFICIENTS, 1],
                state[_LEFT_COEFFICIENTS, 2],
                state[_LEFT_COEFFICIENTS, 3],
            ),
        )
        for row in range(6):
            tangent_array[item * 6 + row, column] = tangent[row]


@wp.kernel(enable_backward=False, module="unique")
def cached_serial_parameterized_cell_terms_kernel(
    data: GVSCellTermsData, derivative_cache: wp.array3d[wp.float64]
):
    """Evaluate one complete cell per CPU thread for a dense batch.

    Args:
        data: Cell inputs and output buffers.
        derivative_cache: Strain derivatives at both Magnus nodes per cell and term.

    Returns:
        None. Writes cell motion, adjoints and tangents.
    """
    item = wp.tid()
    evaluate_parameterized_cell(item, data, derivative_cache)


@wp.func
def prepare_parameterized_cell(
    item: int,
    data: GVSCellTermsData,
    projection_cache: wp.array[CellProjection],
    derivative_cache: wp.array3d[wp.float64],
):
    """Prepare each cell with one thread and retain only column-projection data.

    Args:
        item: Cell index within the supplied arrays.
        data: Native operand structure containing inputs, workspace, and output
            references.
        projection_cache: Caller-owned prepared-cell cache reused across coordinate
            columns.
        derivative_cache: Caller-owned nodal strain-gradient cache, indexed by cell,
            term, and derivative slot.

    Returns:
        None. Writes the results into the caller-owned native output arrays.
    """
    _, length, z1, z2, first, second, state = (
        _prepare_parameterized_cell_with_derivatives(data, derivative_cache, item)
    )
    _write_parameterized_cell_motion(data, item, first, second, state)
    projection = CellProjection()
    projection[0] = first[0]
    projection[1] = second[0]
    projection[2] = state[_MAGNUS]
    projection[3] = state[_LEFT_COEFFICIENTS]
    projection[4] = state[_EXP_COEFFICIENTS]
    projection[5] = state[_TRANSLATION]
    projection[6] = Vec6d(
        state[_ALPHA, 0],
        state[_COMMUTATOR, 0],
        state[_ANGLE_SQ, 0],
        length,
        z1,
        z2,
    )
    projection_cache[item] = projection


@wp.kernel(enable_backward=False, module="unique")
def prepare_parameterized_cells_kernel(
    data: GVSCellTermsData,
    projection_cache: wp.array[CellProjection],
    derivative_cache: wp.array3d[wp.float64],
):
    """Prepare one cell per CUDA thread for a dense batch.

    Args:
        data: Cell inputs and output buffers.
        projection_cache: Per-cell motion and projection coefficients.
        derivative_cache: Strain derivatives at both Magnus nodes per cell and term.

    Returns:
        None. Writes cell motion and the two caches.
    """
    item = wp.tid()
    prepare_parameterized_cell(item, data, projection_cache, derivative_cache)


@wp.func
def project_parameterized_column(
    item: int,
    column: int,
    data: GVSCellTermsData,
    projection_cache: wp.array[CellProjection],
    derivative_cache: wp.array3d[wp.float64],
):
    """Project independent columns without reserving preparation registers.

    Args:
        item: Cell index within the supplied arrays.
        column: Spatial or local coordinate column.
        data: Native operand structure containing inputs, workspace, and output
            references.
        projection_cache: Caller-owned prepared-cell cache reused across coordinate
            columns.
        derivative_cache: Caller-owned nodal strain-gradient cache, indexed by cell,
            term, and derivative slot.

    Returns:
        None. Writes the results into the caller-owned native output arrays.
    """
    cell = projection_cache[item]
    magnus = cell[2]
    if column < 6:
        adjoint_array = data.adjoint
        for row in range(6):
            adjoint_array[item * 6 + row, column] = _adjoint_inverse_entry(
                wp.vec3d(magnus[0], magnus[1], magnus[2]),
                wp.vec3d(cell[5, 0], cell[5, 1], cell[5, 2]),
                cell[6, 2],
                wp.vec3d(cell[4, 0], cell[4, 1], cell[4, 2]),
                row,
                column,
            )
    if column < data.q_link.shape[1]:
        cells = data.strain.starts.shape[1]
        segment = (item // cells) % data.segment_lengths.shape[0]
        g1, g2 = strain_columns_from_derivatives(
            data.strain, segment, column, cell[6, 3], derivative_cache, item
        )
        tangent = _project_parameterized_cell_tangent(
            g1,
            g2,
            cell[0],
            cell[1],
            magnus,
            cell[6, 0],
            cell[6, 1],
            wp.vec4d(cell[3, 0], cell[3, 1], cell[3, 2], cell[3, 3]),
        )
        for row in range(6):
            data.tangent_local[item * 6 + row, column] = tangent[row]


@wp.kernel(enable_backward=False, module="unique")
def project_parameterized_cell_columns_kernel(
    data: GVSCellTermsData,
    projection_cache: wp.array[CellProjection],
    derivative_cache: wp.array3d[wp.float64],
):
    """Project one cached column per CUDA thread for a dense batch.

    Args:
        data: Cell inputs and output buffers.
        projection_cache: Per-cell motion and projection coefficients.
        derivative_cache: Strain derivatives at both Magnus nodes per cell and term.

    Returns:
        None. Writes adjoint and tangent columns.
    """
    item, column = wp.tid()
    project_parameterized_column(item, column, data, projection_cache, derivative_cache)


def launch_parameterized_cell_terms(
    q_link: wp.array2d[wp.float64],
    v_link: wp.array2d[wp.float64],
    kinds: wp.array2d[wp.int32],
    coordinates: wp.array3d[wp.int32],
    basis: wp.array3d[wp.int32],
    weights: wp.array3d[wp.float64],
    starts: wp.array2d[wp.float64],
    angular_scaling: int,
    reference_z1: wp.array2d[wp.float64],
    reference_z2: wp.array2d[wp.float64],
    segment_lengths: wp.array[wp.float64],
    cell_widths: wp.array[wp.float64],
    adjoint: wp.array2d[wp.float64],
    tangent_local: wp.array2d[wp.float64],
    link_velocity: wp.array2d[wp.float64],
    step_velocity: wp.array2d[wp.float64],
    tangent_velocity_dot: wp.array2d[wp.float64],
    projection_cache: wp.array[CellProjection] = None,
    derivative_cache: wp.array3d[wp.float64] = None,
):
    """Evaluate cells using caller-owned outputs and an optional projection cache.

    A cache with one ``CellProjection`` record per cell and a derivative cache
    of shape ``(cells, terms, 6)`` enable separate CUDA preparation/projection
    launches. The latter stores three scalar coordinate derivatives per term
    at each Magnus node. CPU reuses the derivative cache within one serial cell
    launch and does not need a projection cache. CPU calls without derivatives
    resample columns; CUDA calls without both caches use shared block memory.
    Storage must remain valid through evaluation and graph replay. JAX owns the
    buffers as temporary FFI outputs.
    Dispatch reads array shapes and device properties, not configuration values.

    Args:
        q_link: Active link coordinates in public parameterization order, shape
            ``(n,)``.
        v_link: Link coordinate rates, shape ``(n,)``.
        kinds: Native strain term tags: padding, fixed basis, sigmoid, or Gaussian
            pulse.
        coordinates: Native term-to-local-coordinate index table.
        basis: Fixed-basis specification or native basis descriptors used by the
            operation.
        weights: Quadrature weights or strain-component weights as specified by the
            native operand layout.
        starts: Normalized start abscissae for integration cells.
        angular_scaling: Whether angular strain rows use inverse-link-length scaling.
        reference_z1: Physical reference strain samples at the first Magnus nodes.
        reference_z2: Physical reference strain samples at the second Magnus nodes.
        segment_lengths: Physical length of each segment, in metres.
        cell_widths: Normalized width of every integration cell.
        adjoint: Caller-owned inverse cell-adjoint output.
        tangent_local: Caller-owned local body motion-subspace output.
        link_velocity: Caller-owned physical link-strain velocity output.
        step_velocity: Caller-owned relative cell spatial-velocity output.
        tangent_velocity_dot: Caller-owned contracted cell acceleration-bias output.
        projection_cache: Caller-owned prepared-cell cache reused across coordinate
            columns.
        derivative_cache: Caller-owned nodal strain-gradient cache, indexed by cell,
            term, and derivative slot.

    Returns:
        None. Writes the results into the caller-owned native output arrays.
    """
    data = GVSCellTermsData()
    data.q_link, data.v_link = q_link, v_link
    data.strain.kinds, data.strain.coordinates, data.strain.basis = (
        kinds,
        coordinates,
        basis,
    )
    data.strain.weights, data.strain.starts = weights, starts
    data.strain.angular_scaling = angular_scaling
    data.reference_z1, data.reference_z2 = reference_z1, reference_z2
    data.segment_lengths, data.cell_widths = segment_lengths, cell_widths
    data.adjoint, data.tangent_local = adjoint, tangent_local
    data.link_velocity, data.step_velocity, data.tangent_velocity_dot = (
        link_velocity,
        step_velocity,
        tangent_velocity_dot,
    )
    cells = q_link.shape[0] * starts.shape[1]
    has_derivatives = (
        derivative_cache is not None
        and derivative_cache.shape[0] >= cells
        and derivative_cache.shape[1] == kinds.shape[1]
        and derivative_cache.shape[2] == 6
    )
    if q_link.device.is_cpu:
        if has_derivatives:
            wp.launch(
                cached_serial_parameterized_cell_terms_kernel,
                dim=cells,
                inputs=[data, derivative_cache],
                device=q_link.device,
            )
        else:
            wp.launch(
                serial_parameterized_cell_terms_kernel,
                dim=cells,
                inputs=[data],
                device=q_link.device,
            )
    elif (
        projection_cache is not None
        and projection_cache.shape[0] >= cells
        and has_derivatives
    ):
        # Reuse term gradients from preparation across all projection columns.
        # Each stage can use all its lanes and has a smaller register footprint.
        wp.launch(
            prepare_parameterized_cells_kernel,
            dim=cells,
            inputs=[data, projection_cache, derivative_cache],
            block_dim=32,
            device=q_link.device,
        )
        wp.launch(
            project_parameterized_cell_columns_kernel,
            dim=(cells, max(6, q_link.shape[1])),
            inputs=[data, projection_cache, derivative_cache],
            block_dim=32,
            device=q_link.device,
        )
    else:
        wp.launch_tiled(
            cooperative_parameterized_cell_terms_kernel,
            dim=((cells + 3) // 4,),
            inputs=[data],
            block_dim=32,
            device=q_link.device,
        )


parameterized_cell_terms = wp.jax_callable(
    launch_parameterized_cell_terms, num_outputs=7
)
