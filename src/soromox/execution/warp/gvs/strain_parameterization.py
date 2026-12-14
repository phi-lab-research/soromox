# ruff: noqa: SIM109, UP018
"""Native strain sampling shared by GVS forward, directional and recorded execution."""

import numpy as np
import warp as wp

from soromox.execution.warp.common.se3 import Vec6d

BASIS_FAMILY_MONOMIAL = wp.constant(0)
BASIS_FAMILY_LEGENDRE = wp.constant(1)
BASIS_FAMILY_CHEBYSHEV = wp.constant(2)
BASIS_FAMILY_FOURIER = wp.constant(3)
BASIS_FAMILY_GAUSSIAN = wp.constant(4)
BASIS_FAMILY_IMQ = wp.constant(5)


@wp.func
def _basis_slot_value(
    basis_family: int, x: wp.float64, order: int, slot: int
) -> wp.float64:
    """Evaluate one scalar basis slot at a normalized coordinate.

    Args:
        basis_family: Integer basis-family identifier.
        x: Normalized segment coordinate.
        order: Configured basis order.
        slot: Basis slot within one spatial row.

    Returns:
        Scalar basis value for polynomial, orthogonal, Fourier, Gaussian, or
        inverse-multiquadric families.
    """

    value = wp.float64(0.0)
    if basis_family == BASIS_FAMILY_MONOMIAL:
        value = wp.pow(x, wp.float64(slot))
    elif (
        basis_family == BASIS_FAMILY_LEGENDRE or basis_family == BASIS_FAMILY_CHEBYSHEV
    ):
        z = wp.float64(2.0) * x - wp.float64(1.0)
        previous = wp.float64(1.0)
        current = z
        if slot == 0:
            value = previous
        elif slot == 1:
            value = current
        else:
            n = int(1)
            while n < slot:
                next_value = wp.float64(0.0)
                if basis_family == BASIS_FAMILY_LEGENDRE:
                    nf = wp.float64(n)
                    next_value = (
                        (wp.float64(2.0) * nf + wp.float64(1.0)) * z * current
                        - nf * previous
                    ) / (nf + wp.float64(1.0))
                else:
                    next_value = wp.float64(2.0) * z * current - previous
                previous = current
                current = next_value
                n += 1
            value = current
    elif basis_family == BASIS_FAMILY_FOURIER:
        if slot == 0:
            value = wp.float64(1.0)
        else:
            mode = (slot + 1) // 2
            angle = wp.float64(2.0) * wp.float64(wp.pi) * wp.float64(mode) * x
            if slot % 2 == 1:
                value = wp.cos(angle)
            else:
                value = wp.sin(angle)
    elif basis_family == BASIS_FAMILY_GAUSSIAN or basis_family == BASIS_FAMILY_IMQ:
        order_safe = wp.max(order, 1)
        center = wp.float64(slot) / wp.float64(order_safe)
        delta = x - center
        if order == 0:
            if slot == 0:
                value = wp.float64(1.0)
        elif basis_family == BASIS_FAMILY_GAUSSIAN:
            c = (
                wp.float64(2.0)
                * wp.sqrt(wp.log(wp.float64(2.0)))
                * wp.float64(order_safe)
            )
            value = wp.exp(-delta * delta * c * c)
        else:
            c = wp.float64(2.0) * wp.sqrt(wp.float64(3.0)) * wp.float64(order_safe)
            value = wp.float64(1.0) / wp.sqrt(wp.float64(1.0) + delta * delta * c * c)
    return value


@wp.struct
class GVSStrainData:
    """Non-owning field descriptors shared by native GVS consumers.

    Arrays have shapes (segments, terms), (segments, terms, 3) for coordinate
    indices and basis metadata, and (segments, terms, 6) for numeric weights.
    References and lengths remain in the parent operands so design updates alias
    the same physical leaves. Empty descriptors select the existing linear path.
    """

    kinds: wp.array2d[wp.int32]
    coordinates: wp.array3d[wp.int32]
    basis: wp.array3d[wp.int32]
    weights: wp.array3d[wp.float64]
    starts: wp.array2d[wp.float64]
    angular_scaling: int
    mapping: wp.array2d[wp.int32]
    global_coordinates: int


@wp.func
def strain_coordinate(
    data: GVSStrainData, q: wp.array2d[wp.float64], segment: int, item: int, local: int
) -> wp.float64:
    """One scalar coordinate selected by the native term descriptor.

    Args:
        data: Native operand structure containing inputs, workspace, and output
            references.
        q: Configuration coordinates in the ordering expected by this operation.
        segment: Segment index or resolved segment parameters for this operation.
        item: Flattened simulation/segment/cell work-item index.
        local: Coordinate slot within one native strain term.

    Returns:
        One scalar coordinate selected by the native term descriptor.
    """
    column = local
    if data.global_coordinates != 0:
        column = data.mapping[segment, local]
    return q[item, column]


StrainSample = wp.types.matrix(shape=(3, 6), dtype=wp.float64)


@wp.func
def profile(kind: int, z: wp.float64):
    """Scalar shape value and its first two argument derivatives.

    Args:
        kind: Requested material response or native strain-family tag, as specified by
            the caller.
        z: Dimensionless argument of the scalar shape profile.

    Returns:
        Scalar shape value and its first two argument derivatives.
    """
    f = wp.exp(-z * z)
    first = -wp.float64(2.0) * z * f
    second = (wp.float64(4.0) * z * z - wp.float64(2.0)) * f
    if kind == 2:
        if z >= wp.float64(0.0):
            e = wp.exp(-z)
            f = e / (wp.float64(1.0) + e)
        else:
            f = wp.float64(1.0) / (wp.float64(1.0) + wp.exp(z))
        first = -f * (wp.float64(1.0) - f)
        second = f * (wp.float64(1.0) - f) * (wp.float64(1.0) - wp.float64(2.0) * f)
    return f, first, second


@wp.func
def _strain_term_motion(
    data: GVSStrainData,
    segment: int,
    term: int,
    kind: int,
    s: wp.float64,
    q: wp.array2d[wp.float64],
    qd: wp.array2d[wp.float64],
    item: int,
):
    """Evaluate one scalar term's motion and coordinate gradient analytically.

    Args:
        data: Native operand structure containing inputs, workspace, and output
            references.
        segment: Segment index or resolved segment parameters for this operation.
        term: Zero-based scalar term index within a native strain descriptor.
        kind: Requested material response or native strain-family tag, as specified by
            the caller.
        s: Normalized reference-link abscissa in ``[0, 1]``.
        q: Configuration coordinates in the ordering expected by this operation.
        qd: Generalized velocities corresponding to the configuration.
        item: Flattened simulation/segment/cell work-item index.

    Returns:
        Scalar value/rate/bias vector and the three local coordinate derivatives.
    """
    gradient = wp.vec3d()
    ia = data.coordinates[segment, term, 0]
    a, av = (
        strain_coordinate(data, q, segment, item, ia),
        strain_coordinate(data, qd, segment, item, ia),
    )
    value, rate, bias = wp.float64(0.0), wp.float64(0.0), wp.float64(0.0)
    if kind == 1:
        basis = _basis_slot_value(
            data.basis[segment, term, 0],
            s,
            data.basis[segment, term, 1],
            data.basis[segment, term, 2],
        )
        value, rate = a * basis, av * basis
        gradient = wp.vec3d(basis, wp.float64(0.0), wp.float64(0.0))
    else:
        ib, ic = (
            data.coordinates[segment, term, 1],
            data.coordinates[segment, term, 2],
        )
        b, c = (
            strain_coordinate(data, q, segment, item, ib),
            strain_coordinate(data, q, segment, item, ic),
        )
        bv, cv = (
            strain_coordinate(data, qd, segment, item, ib),
            strain_coordinate(data, qd, segment, item, ic),
        )
        distance = s - c
        z, zd, zdd = (
            b * distance,
            bv * distance - b * cv,
            -wp.float64(2.0) * bv * cv,
        )
        f, first, second = profile(kind, z)
        gradient = wp.vec3d(f, a * first * distance, -a * first * b)
        value = a * f
        rate = av * f + a * first * zd
        bias = wp.float64(2.0) * av * first * zd + a * (second * zd * zd + first * zdd)
    return wp.vec3d(value, rate, bias), gradient


@wp.func
def strain_sample(
    data: GVSStrainData,
    segment: int,
    s: wp.float64,
    q: wp.array2d[wp.float64],
    qd: wp.array2d[wp.float64],
    item: int,
    length: wp.float64,
) -> StrainSample:
    """Three six-component rows: strain increment, strain rate, and acceleration bias.

    Args:
        data: Native operand structure containing inputs, workspace, and output
            references.
        segment: Segment index or resolved segment parameters for this operation.
        s: Normalized reference-link abscissa in ``[0, 1]``.
        q: Configuration coordinates in the ordering expected by this operation.
        qd: Generalized velocities corresponding to the configuration.
        item: Flattened simulation/segment/cell work-item index.
        length: Physical reference link length in metres.

    Returns:
        Three six-component rows: strain increment, strain rate, and acceleration bias.
    """
    result = StrainSample()
    for term in range(data.kinds.shape[1]):
        kind = data.kinds[segment, term]
        if kind != 0:
            motion, gradient = _strain_term_motion(
                data, segment, term, kind, s, q, qd, item
            )
            for row in range(6):
                weight = data.weights[segment, term, row]
                if row < 3 and data.angular_scaling != 0:
                    weight = weight / length
                result[0, row] += weight * motion[0]
                result[1, row] += weight * motion[1]
                result[2, row] += weight * motion[2]
    return result


@wp.func
def strain_sample_with_derivatives(
    data: GVSStrainData,
    segment: int,
    s: wp.float64,
    q: wp.array2d[wp.float64],
    qd: wp.array2d[wp.float64],
    item: int,
    length: wp.float64,
    derivative_cache: wp.array3d[wp.float64],
    cell: int,
    node: int,
) -> StrainSample:
    """Sample motion and retain three derivatives per term at each Magnus node.

    Args:
        data: Native operand structure containing inputs, workspace, and output
            references.
        segment: Segment index or resolved segment parameters for this operation.
        s: Normalized reference-link abscissa in ``[0, 1]``.
        q: Configuration coordinates in the ordering expected by this operation.
        qd: Generalized velocities corresponding to the configuration.
        item: Flattened simulation/segment/cell work-item index.
        length: Physical reference link length in metres.
        derivative_cache: Caller-owned nodal strain-gradient cache, indexed by cell,
            term, and derivative slot.
        cell: Flattened cell-cache row index.
        node: Magnus node index, zero or one.

    Returns:
        Strain-motion sample; nodal term gradients are additionally written to the
        supplied cache.
    """
    result = StrainSample()
    for term in range(data.kinds.shape[1]):
        kind = data.kinds[segment, term]
        gradient = wp.vec3d()
        if kind != 0:
            motion, gradient = _strain_term_motion(
                data, segment, term, kind, s, q, qd, item
            )
            for row in range(6):
                weight = data.weights[segment, term, row]
                if row < 3 and data.angular_scaling != 0:
                    weight = weight / length
                result[0, row] += weight * motion[0]
                result[1, row] += weight * motion[1]
                result[2, row] += weight * motion[2]
        for coordinate in range(3):
            derivative_cache[cell, term, 3 * node + coordinate] = gradient[coordinate]
    return result


@wp.func
def strain_columns_from_derivatives(
    data: GVSStrainData,
    segment: int,
    column: int,
    length: wp.float64,
    cache: wp.array3d[wp.float64],
    cell: int,
):
    """Reconstruct both nodal Jacobian columns from current cached term gradients.

    Args:
        data: Native operand structure containing inputs, workspace, and output
            references.
        segment: Segment index or resolved segment parameters for this operation.
        column: Local generalized-coordinate column assigned to this thread.
        length: Physical reference link length in metres.
        cache: Prepared nodal strain gradients reused by coordinate-column projection.
        cell: Flattened cell-cache row index.

    Returns:
        First and second nodal strain-Jacobian columns, each a six-vector.
    """
    first, second = Vec6d(), Vec6d()
    for term in range(data.kinds.shape[1]):
        kind = data.kinds[segment, term]
        ia, ib, ic = (
            data.coordinates[segment, term, 0],
            data.coordinates[segment, term, 1],
            data.coordinates[segment, term, 2],
        )
        relevant = column == ia or (kind != 1 and (column == ib or column == ic))
        if kind != 0 and relevant:
            g1, g2 = wp.float64(0.0), wp.float64(0.0)
            if column == ia:
                g1 += cache[cell, term, 0]
                g2 += cache[cell, term, 3]
            if kind != 1:
                if column == ib:
                    g1 += cache[cell, term, 1]
                    g2 += cache[cell, term, 4]
                if column == ic:
                    g1 += cache[cell, term, 2]
                    g2 += cache[cell, term, 5]
            for row in range(6):
                weight = data.weights[segment, term, row]
                if row < 3 and data.angular_scaling != 0:
                    weight = weight / length
                first[row] += weight * g1
                second[row] += weight * g2
    return first, second


@wp.func
def strain_column(
    data: GVSStrainData,
    segment: int,
    s: wp.float64,
    q: wp.array2d[wp.float64],
    item: int,
    column: int,
    length: wp.float64,
) -> Vec6d:
    """One six-component column of the physical strain-coordinate Jacobian.

    Args:
        data: Native operand structure containing inputs, workspace, and output
            references.
        segment: Segment index or resolved segment parameters for this operation.
        s: Normalized reference-link abscissa in ``[0, 1]``.
        q: Configuration coordinates in the ordering expected by this operation.
        item: Flattened simulation/segment/cell work-item index.
        column: Local generalized-coordinate column assigned to this thread.
        length: Physical reference link length in metres.

    Returns:
        One six-component column of the physical strain-coordinate Jacobian.
    """
    result = Vec6d()
    for term in range(data.kinds.shape[1]):
        kind = data.kinds[segment, term]
        if kind != 0:
            ia = data.coordinates[segment, term, 0]
            gradient = wp.float64(0.0)
            if kind == 1:
                if column == ia:
                    gradient = _basis_slot_value(
                        data.basis[segment, term, 0],
                        s,
                        data.basis[segment, term, 1],
                        data.basis[segment, term, 2],
                    )
            else:
                ib, ic = (
                    data.coordinates[segment, term, 1],
                    data.coordinates[segment, term, 2],
                )
                a, b, c = (
                    strain_coordinate(data, q, segment, item, ia),
                    strain_coordinate(data, q, segment, item, ib),
                    strain_coordinate(data, q, segment, item, ic),
                )
                distance = s - c
                f, first, second = profile(kind, b * distance)
                if column == ia:
                    gradient += f
                if column == ib:
                    gradient += a * first * distance
                if column == ic:
                    gradient -= a * first * b
            for row in range(6):
                weight = data.weights[segment, term, row]
                if row < 3 and data.angular_scaling != 0:
                    weight = weight / length
                result[row] += weight * gradient
    return result


def sample_strain_data(strain, mapping):
    """Read strain coordinates directly from a rod's internal configuration.

    Cells use padded segment rows. Material samples share the same strain
    coefficients but need the mapping past preceding joints and segments.

    Args:
        strain: Cell strain descriptor, or None for a fixed basis.
        mapping: Segment-local to internal coordinate indices.

    Returns:
        A separate sampling descriptor sharing the cell coefficient arrays.
    """
    result = GVSStrainData()
    if strain is None:
        return result
    for name, field in GVSStrainData.vars.items():
        if name in ("mapping", "global_coordinates"):
            continue
        value = getattr(strain, name)
        if value is None:
            # Recorded layouts need array views even for inactive fields.
            value = wp.empty(
                (0,) * field.type.ndim, dtype=field.type.dtype, device=mapping.device
            )
        setattr(result, name, value)
    result.mapping = mapping
    result.global_coordinates = 1
    return result


def native_strain_data(operands, *, device, requires_grad=False):
    """Copy host descriptors once; evaluation subsequently uses native arrays only.

    Args:
        operands: Kernel-independent arrays and layout metadata for native execution.
        device: Warp device on which buffers and kernels are created.
        requires_grad: Whether native arrays participate in recorded Warp
            differentiation.

    Returns:
        Native Warp descriptor structure backed by the supplied operand arrays.
    """

    result = GVSStrainData()
    if operands is not None:
        for name in ("kinds", "coordinates", "basis", "weights", "starts"):
            dtype = (
                wp.int32 if name in ("kinds", "coordinates", "basis") else wp.float64
            )
            setattr(
                result,
                name,
                wp.array(
                    np.asarray(getattr(operands, name)),
                    dtype=dtype,
                    device=device,
                    requires_grad=requires_grad and name == "weights",
                ),
            )
        result.angular_scaling = int(operands.angular_scaling)
    return result


@wp.func
def strain_value(
    data: GVSStrainData,
    segment: int,
    s: wp.float64,
    q: wp.array2d[wp.float64],
    item: int,
    length: wp.float64,
) -> Vec6d:
    """Physical six-component strain increment, excluding reference strain.

    Args:
        data: Native operand structure containing inputs, workspace, and output
            references.
        segment: Segment index or resolved segment parameters for this operation.
        s: Normalized reference-link abscissa in ``[0, 1]``.
        q: Configuration coordinates in the ordering expected by this operation.
        item: Flattened simulation/segment/cell work-item index.
        length: Physical reference link length in metres.

    Returns:
        Physical six-component strain increment, excluding reference strain.
    """
    result = Vec6d()
    for term in range(data.kinds.shape[1]):
        kind = data.kinds[segment, term]
        if kind != 0:
            a = strain_coordinate(
                data, q, segment, item, data.coordinates[segment, term, 0]
            )
            value = wp.float64(0.0)
            if kind == 1:
                value = a * _basis_slot_value(
                    data.basis[segment, term, 0],
                    s,
                    data.basis[segment, term, 1],
                    data.basis[segment, term, 2],
                )
            else:
                b = strain_coordinate(
                    data, q, segment, item, data.coordinates[segment, term, 1]
                )
                c = strain_coordinate(
                    data, q, segment, item, data.coordinates[segment, term, 2]
                )
                f, first, second = profile(kind, b * (s - c))
                value = a * f
            for row in range(6):
                weight = data.weights[segment, term, row]
                if row < 3 and data.angular_scaling != 0:
                    weight = weight / length
                result[row] += weight * value
    return result
