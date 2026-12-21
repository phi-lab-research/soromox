"""Directional spatial rod dynamics using FP64 Warp jets.

A spatial vector is two three-vector jets in angular, linear order. Each thread
transports one column of the body Jacobian through the same Magnus increments
as the ordinary evaluator. Two additional columns carry motion and gravity.
"""

from typing import Any

import warp as wp

from .basis import _basis_slot_value
from .strain import RodStrainData, profile

wp.set_module_options({"enable_backward": False, "max_unroll": 1})
J = wp.JetSpace(1, dtype=wp.float64)


@wp.struct
class Spatial:
    """Spatial quantity with one FP64 direction per component.

    Attributes:
        w: Angular three-vector.
        u: Linear three-vector.
    """

    w: J.vec3
    u: J.vec3


@wp.struct
class RodJetData:
    """Joint and cell data shared by spatial rod derivatives.

    Attributes:
        floating: Whether the state starts with a free spatial base.
        cells: Padded cell count per segment.
        points: Mass samples per segment, including tip inertia when present.
        joint_basis: Joint motion columns in angular, linear order.
        joint_reference: Joint reference twists.
        joint_local_to_global: Local joint columns mapped to internal coordinates.
        link_local_to_global: Local link columns mapped to internal coordinates.
        link_basis_rows: Spatial component of each sparse basis column.
        link_basis_z1_values: Scaled basis at the first Magnus node.
        link_basis_z2_values: Scaled basis at the second Magnus node.
        link_reference_z1: Reference strain at the first Magnus node.
        link_reference_z2: Reference strain at the second Magnus node.
        link_constant_strain: Segments that use one constant strain sample.
        segment_lengths: Segment lengths in meters and their directions.
        cell_widths: Normalized widths of integration cells.
        weighted_masses: Weighted diagonal or full spatial inertias at mass samples.
        gravity: Root gravity in spatial coordinates.
        strain: Coefficients and coordinate maps for nonlinear strain fields.
    """

    floating: bool
    cells: int
    points: int
    joint_basis: wp.array2d[wp.float64]
    joint_reference: wp.array2d[wp.float64]
    joint_local_to_global: wp.array2d[wp.int32]
    link_local_to_global: wp.array2d[wp.int32]
    link_basis_rows: wp.array2d[wp.int32]
    link_basis_z1_values: wp.array2d[J.scalar]
    link_basis_z2_values: wp.array2d[J.scalar]
    link_reference_z1: wp.array2d[wp.float64]
    link_reference_z2: wp.array2d[wp.float64]
    link_constant_strain: wp.array[wp.int32]
    segment_lengths: wp.array[J.scalar]
    cell_widths: wp.array[wp.float64]
    weighted_masses: wp.array2d[J.scalar]
    gravity: wp.array[wp.float64]
    strain: RodStrainData


@wp.func
def add(left: Spatial, right: Spatial):
    """Add two spatial quantities.

    Args:
        left: First spatial vector.
        right: Second spatial vector.

    Returns:
        Componentwise sum with both directions propagated.
    """
    return Spatial(left.w + right.w, left.u + right.u)


@wp.func
def scale(vector: Spatial, factor: Any):
    """Scale both parts of a spatial vector.

    Args:
        vector: Spatial quantity to scale.
        factor: Scalar or scalar Jet.

    Returns:
        Scaled spatial vector.
    """
    return Spatial(vector.w * factor, vector.u * factor)


@wp.func
def bracket(left: Spatial, right: Spatial):
    """Evaluate the spatial Lie bracket.

    Args:
        left: First twist.
        right: Second twist.

    Returns:
        The twist ad(left) applied to right.
    """
    return Spatial(
        wp.cross(left.w, right.w), wp.cross(left.w, right.u) + wp.cross(left.u, right.w)
    )


@wp.func
def component(vector: Spatial, row: int):
    """Read one component in angular, linear order.

    Args:
        vector: Spatial quantity to read.
        row: Component index from zero through five.

    Returns:
        Scalar Jet for the requested row.
    """
    if row < 3:
        return vector.w[row]
    return vector.u[row - 3]


@wp.func
def _entry(vector: J.vec3, index: int, value: J.scalar):
    """Add a scalar contribution to one vector entry.

    Args:
        vector: Three-vector Jet.
        index: Component index from zero through two.
        value: Scalar Jet to add.

    Returns:
        Updated vector Jet.
    """
    vector[index] = vector[index] + value
    return vector


@wp.func
def accumulate(vector: Spatial, row: int, value: J.scalar):
    """Accumulate a contribution in one spatial component.

    Args:
        vector: Spatial quantity to update.
        row: Component index from zero through five.
        value: Scalar Jet to add.

    Returns:
        Spatial vector with the selected component updated.
    """
    if row < 3:
        return Spatial(_entry(vector.w, row, value), vector.u)
    return Spatial(vector.w, _entry(vector.u, row - 3, value))


@wp.func
def field(
    strain: RodStrainData,
    segment: int,
    fraction: wp.float64,
    term: int,
    column: int,
    mapping: wp.array2d[wp.int32],
    q: wp.array2d[J.scalar],
    v: wp.array2d[J.scalar],
    environment: int,
    base_dofs: int,
):
    """Sample one term of a spatial strain field.

    Args:
        strain: Term types, basis coefficients and component weights.
        segment: Segment index.
        fraction: Normalized arc length in this segment.
        term: Term index in the segment.
        column: Velocity column including base degrees of freedom.
        mapping: Local to internal coordinate map.
        q: Configuration Jets by environment.
        v: Velocity Jets by environment.
        environment: Row of q and v to read.
        base_dofs: Number of base velocities, zero or six.

    Returns:
        Term value, time derivative, convective acceleration and derivative with
        respect to the selected coordinate.
    """
    kind = strain.kinds[segment, term]
    i = mapping[segment, strain.coordinates[segment, term, 0]] + base_dofs
    offset = int(base_dofs > 0)
    a, av = q[environment, i + offset], v[environment, i]
    zero = J.constant(wp.float64(0.0))
    gradient = zero
    if kind == 1:
        b0 = _basis_slot_value(
            strain.basis[segment, term, 0],
            fraction,
            strain.basis[segment, term, 1],
            strain.basis[segment, term, 2],
        )
        if i == column:
            gradient = J.constant(b0)
        return a * b0, av * b0, zero, gradient
    j = mapping[segment, strain.coordinates[segment, term, 1]] + base_dofs
    k = mapping[segment, strain.coordinates[segment, term, 2]] + base_dofs
    b, c = q[environment, j + offset], q[environment, k + offset]
    bv, cv = v[environment, j], v[environment, k]
    distance = fraction - c
    rate = bv * distance - b * cv
    f, df, ddf = profile(kind, b * distance)
    if i == column:
        gradient += f
    if j == column:
        gradient += a * df * distance
    if k == column:
        gradient -= a * df * b
    bias = wp.float64(2.0) * df * (av * rate - a * bv * cv) + a * ddf * rate * rate
    return a * f, av * f + a * df * rate, bias, gradient


@wp.func
def sample(
    model: RodJetData,
    segment: int,
    item: int,
    node: int,
    column: int,
    q: wp.array2d[J.scalar],
    v: wp.array2d[J.scalar],
    environment: int,
):
    """Sample a joint (node zero) or one of the two Magnus abscissae.

    Args:
        model: Rod geometry and strain data.
        segment: Segment index.
        item: Flattened cell index, unused for joints.
        node: Zero for a joint, one or two for a Magnus node.
        column: Velocity column including the optional base.
        q: Configuration Jets by environment.
        v: Velocity Jets by environment.
        environment: Row of q and v to read.

    Returns:
        Spatial strain, strain rate, convective acceleration and one basis column.
    """
    base = 6 if model.floating else 0
    offset = 7 if model.floating else 0
    x, xd, xdd, b = Spatial(), Spatial(), Spatial(), Spatial()
    for r in range(6):
        ref = model.joint_reference[segment, r]
        if node == 1:
            ref = model.link_reference_z1[item, r]
        elif node == 2:
            ref = model.link_reference_z2[item, r]
        x = accumulate(x, r, J.constant(ref))
    if node != 0 and model.strain.kinds.shape[0] > 0:
        z = (
            model.strain.starts[segment, item % model.cells]
            + (
                wp.float64(0.5)
                + wp.float64(2 * node - 3) * wp.sqrt(wp.float64(3.0)) / wp.float64(6.0)
            )
            * model.cell_widths[item]
        )
        for t in range(model.strain.kinds.shape[1]):
            if model.strain.kinds[segment, t] != 0:
                a, av, ab, aj = field(
                    model.strain,
                    segment,
                    z,
                    t,
                    column,
                    model.link_local_to_global,
                    q,
                    v,
                    environment,
                    base,
                )
                for row in range(6):
                    weight = J.constant(model.strain.weights[segment, t, row])
                    if row < 3 and model.strain.angular_scaling != 0:
                        weight = weight / model.segment_lengths[segment]
                    x = accumulate(x, row, a * weight)
                    xd = accumulate(xd, row, av * weight)
                    xdd = accumulate(xdd, row, ab * weight)
                    b = accumulate(b, row, aj * weight)
    else:
        for local in range(model.link_local_to_global.shape[1]):
            i = model.link_local_to_global[segment, local]
            if node == 0:
                i = model.joint_local_to_global[segment, local]
            if i >= 0:
                for row in range(6):
                    value = J.constant(wp.float64(0.0))
                    if node == 0:
                        value = J.constant(model.joint_basis[segment * 6 + row, local])
                    elif model.link_basis_rows[segment, local] == row:
                        value = model.link_basis_z1_values[item, local]
                        if node == 2:
                            value = model.link_basis_z2_values[item, local]
                    x = accumulate(x, row, q[environment, i + offset] * value)
                    xd = accumulate(xd, row, v[environment, i + base] * value)
                    if i + base == column:
                        b = accumulate(b, row, value)
    return x, xd, xdd, b


@wp.func
def increment(
    model: RodJetData,
    segment: int,
    cell: int,
    column: int,
    q: wp.array2d[J.scalar],
    v: wp.array2d[J.scalar],
    environment: int,
):
    """Evaluate the Magnus increment and its time and coordinate variations.

    Args:
        model: Rod geometry and strain data.
        segment: Segment index.
        cell: Local cell index, or minus one for the joint.
        column: Velocity column including the optional base.
        q: Configuration Jets by environment.
        v: Velocity Jets by environment.
        environment: Row of q and v to read.

    Returns:
        Integrated twist, time derivative, acceleration bias and coordinate derivative.
    """
    item = segment * model.cells + cell
    if cell < 0:
        return sample(model, segment, item, 0, column, q, v, environment)
    x, xd, xdd, b = sample(model, segment, item, 1, column, q, v, environment)
    h = model.segment_lengths[segment] * model.cell_widths[item]
    if model.link_constant_strain[segment] != 0 and model.strain.kinds.shape[0] == 0:
        return scale(x, h), scale(xd, h), scale(xdd, h), scale(b, h)
    y, yd, ydd, c = sample(model, segment, item, 2, column, q, v, environment)
    a = h * wp.float64(0.5)
    k = wp.sqrt(wp.float64(3.0)) * h * h / wp.float64(12.0)
    xi = add(scale(add(x, y), a), scale(bracket(x, y), k))
    rate = add(scale(add(xd, yd), a), scale(add(bracket(xd, y), bracket(x, yd)), k))
    cross = add(
        add(bracket(xdd, y), bracket(x, ydd)), scale(bracket(xd, yd), wp.float64(2.0))
    )
    bias = add(scale(add(xdd, ydd), a), scale(cross, k))
    basis = add(scale(add(b, c), a), scale(add(bracket(b, y), bracket(x, c)), k))
    return xi, rate, bias, basis


@wp.func
def transport(
    increment: Spatial,
    rate: Spatial,
    source: Spatial,
    source_rate: Spatial,
    initial: Spatial,
    initial_bias: Spatial,
    motion: bool,
):
    """Transport a spatial column through an exponential increment.

    The Taylor recurrence integrates Y' = source - ad(increment) Y and its time
    derivative. Splitting rotations into pieces of at most half a radian avoids
    division by the angle at straight configurations.

    Args:
        increment: Integrated spatial twist.
        rate: Time derivative of the twist.
        source: Local contribution to the transported column.
        source_rate: Time derivative of the local contribution.
        initial: Column at the start of this interval.
        initial_bias: Convective acceleration at the start of this interval.
        motion: Whether to propagate convective acceleration as well.

    Returns:
        Transported column and its acceleration bias.
    """
    count = 1 + int(wp.length(increment.w.value) * wp.float64(2.0))
    result, bias = initial, initial_bias
    for _piece in range(count):
        term = add(source, bracket(result, increment))
        dterm = Spatial()
        if motion:
            dterm = add(
                source_rate, add(bracket(bias, increment), bracket(result, rate))
            )
        for order in range(1, 20):
            factor = wp.float64(1.0) / wp.float64(order * count)
            term = scale(term, factor)
            result = add(result, term)
            if motion:
                dterm = scale(dterm, factor)
                bias = add(bias, dterm)
                dterm = add(bracket(dterm, increment), bracket(term, rate))
            term = bracket(term, increment)
    return result, bias


@wp.kernel
def seed(
    values: wp.array[wp.float64],
    directions: wp.array[wp.float64],
    output: wp.array[J.scalar],
):
    """Pack one FP64 direction with each scalar.

    Args:
        values: Flattened primal array.
        directions: Flattened direction or a null array for zero direction.
        output: Destination scalar Jets.

    Returns:
        None. Writes one Jet per input element.
    """
    i = wp.tid()
    if directions:
        output[i] = J.directional(values[i], directions[i])
    else:
        output[i] = J.constant(values[i])


@wp.kernel
def chain(
    model: RodJetData,
    q: wp.array2d[J.scalar],
    v: wp.array2d[J.scalar],
    history: wp.array3d[Spatial],
):
    """Store body Jacobians, motion, bias and gravity at each mass point.

    Args:
        model: Rod geometry, inertia and strain data.
        q: Configuration Jets by environment.
        v: Velocity Jets by environment.
        history: Destination indexed by environment, mass sample and column.

    Returns:
        None. Writes velocity columns followed by motion, gravity and acceleration
        bias.
    """
    environment, column = wp.tid()
    velocity_count = v.shape[1]
    motion = column == velocity_count
    y, a = Spatial(), Spatial()
    if column == velocity_count + 1:
        for r in range(6):
            y = accumulate(y, r, J.constant(model.gravity[r]))
    if model.floating:
        if motion:
            for r in range(6):
                y = accumulate(y, r, v[environment, r])
        elif column < 6:
            y = accumulate(y, column, J.constant(wp.float64(1.0)))
        rot = wp.normalize(
            J.make_quat(
                q[environment, 0],
                q[environment, 1],
                q[environment, 2],
                q[environment, 3],
            )
        )
        y = Spatial(wp.quat_rotate_inv(rot, y.w), wp.quat_rotate_inv(rot, y.u))
        if motion:
            a = Spatial(a.w, -wp.cross(y.w, y.u))
    for segment in range(model.segment_lengths.shape[0]):
        for cell in range(-1, model.cells):
            x, xd, xdd, b = increment(model, segment, cell, column, q, v, environment)
            if motion:
                b = xd
            y, a = transport(x, xd, b, xdd, y, a, motion)
            if cell >= 0 and cell < model.points:
                item = segment * model.points + cell
                history[environment, item, column] = y
                if motion:
                    history[environment, item, velocity_count + 2] = a


@wp.func
def mass(model: RodJetData, item: int, vector: Spatial):
    """Apply weighted sectional inertia.

    Args:
        model: Rod data with diagonal or full inertia.
        item: Flattened mass sample index.
        vector: Motion or acceleration in body coordinates.

    Returns:
        Weighted spatial momentum or wrench.
    """
    result = Spatial()
    for i in range(6):
        value = J.constant(wp.float64(0.0))
        if model.weighted_masses.shape[1] == 6:
            value = component(vector, i) * model.weighted_masses[item, i]
        else:
            for j in range(6):
                value += component(vector, j) * model.weighted_masses[item, i * 6 + j]
        result = accumulate(result, i, value)
    return result


@wp.kernel
def project(
    model: RodJetData,
    history: wp.array3d[Spatial],
    inertia: wp.array3d[wp.float64],
    bias: wp.array2d[wp.float64],
    gravity: wp.array2d[wp.float64],
    d_inertia: wp.array3d[wp.float64],
    d_bias: wp.array2d[wp.float64],
    d_gravity: wp.array2d[wp.float64],
):
    """Project inertia, convective wrench and signed gravity onto each column.

    Args:
        model: Weighted inertias and geometry.
        history: Body columns and motion at mass samples.
        inertia: Destination mass matrices.
        bias: Destination velocity bias vectors.
        gravity: Destination gravity vectors.
        d_inertia: Directional mass matrices.
        d_bias: Directional velocity bias vectors.
        d_gravity: Directional gravity vectors.

    Returns:
        None. Writes each value and its directional derivative.
    """
    environment, i, j = wp.tid()
    velocity_count = bias.shape[1]
    total = J.constant(wp.float64(0.0))
    for k in range(history.shape[1]):
        y = history[environment, k, i]
        force = mass(model, k, history[environment, k, j])
        if j == velocity_count:
            v = history[environment, k, velocity_count]
            convective = Spatial(
                wp.cross(v.w, force.w) + wp.cross(v.u, force.u), wp.cross(v.w, force.u)
            )
            force = add(
                mass(model, k, history[environment, k, velocity_count + 2]), convective
            )
        total += wp.dot(y.w, force.w) + wp.dot(y.u, force.u)
    if j == velocity_count:
        bias[environment, i] = total.value
        d_bias[environment, i] = total.grad[0]
    elif j == velocity_count + 1:
        gravity[environment, i] = -total.value
        d_gravity[environment, i] = -total.grad[0]
    else:
        inertia[environment, i, j] = total.value
        d_inertia[environment, i, j] = total.grad[0]


def physical_operand(parameters, name, default):
    """Validate replacement buffers before the kernels use topology indices.

    Args:
        parameters: Prepared physical inputs or None for authored values.
        name: Canonical operand name.
        default: Array defining the expected device and shape.

    Returns:
        Matching FP64 or Jet array.
    """
    if parameters is None:
        return default
    x = getattr(parameters, name)
    if (
        not isinstance(x, wp.array)
        or x.dtype not in (wp.float64, J.scalar)
        or x.device != default.device
        or not x.is_contiguous
        or not (
            x.shape == default.shape
            or (name == "weighted_masses" and x.shape == (default.shape[0], 36))
        )
    ):
        raise ValueError(f"Incompatible {name} for this rod on {default.device}")
    return x


def model_data(recorder, parameters):
    """Bind immutable topology and the current physical arrays.

    Args:
        recorder: Spatial dynamics recorder that owns the topology.
        parameters: Optional prepared physical operands.

    Returns:
        Rod descriptor with directions on physical operands.
    """
    m = RodJetData()
    m.floating, m.cells, m.points = recorder.floating, recorder.cells, recorder.points
    m.gravity, m.strain = recorder.gravity, recorder.strain
    arrays = recorder.arrays
    for name in RodJetData.vars:
        if name in arrays:
            value = arrays[name]
            if name in (
                "link_basis_z1_values",
                "link_basis_z2_values",
                "segment_lengths",
                "weighted_masses",
            ):
                value = seeded(physical_operand(parameters, name, value))
            setattr(m, name, value)
    return m


def launch_dynamics_jvp(recorder, q, v, dq, dv, outputs, tangents, parameters):
    """Launch the directional dynamics kernels for a homogeneous spatial batch.

    Args:
        recorder: Spatial dynamics recorder that owns the topology.
        q: FP64 configurations.
        v: FP64 velocities.
        dq: Configuration directions.
        dv: Velocity directions.
        outputs: Destination dynamics terms.
        tangents: Destination directional terms.
        parameters: Optional physical operands for this model.

    Returns:
        None. Writes inertia, bias and gravity and their variations.
    """
    m = model_data(recorder, parameters)
    device = recorder.device
    qs, vs = seeded(q, dq), seeded(v, dv)
    batch, n = v.shape
    history = wp.empty(
        (batch, m.weighted_masses.shape[0], n + 3), dtype=Spatial, device=device
    )
    wp.launch(chain, (batch, n + 2), [m, qs, vs, history], device=device)
    args = [a for t in (outputs, tangents) for a in (t.inertia, t.bias, t.gravity)]
    wp.launch(project, (batch, n, n + 2), [m, history, *args], device=device)


@wp.func
def strain_pair(
    strain: RodStrainData,
    mapping: wp.array2d[wp.int32],
    q: wp.array2d[J.scalar],
    segment: int,
    fraction: wp.float64,
    length: J.scalar,
    column: int,
    environment: int = 0,
    base_dofs: int = 0,
):
    """Sample nonlinear strain and a column of its coordinate derivative.

    Args:
        strain: Field coefficients and coordinate maps.
        mapping: Local to internal coordinate map.
        q: Configuration Jets, optionally including the floating base.
        segment: Segment index.
        fraction: Normalized arc length in the segment.
        length: Physical length and its direction.
        column: Velocity column including the optional base.
        environment: Row of q to read.
        base_dofs: Number of leading base velocities, zero or six.

    Returns:
        Strain increment and the selected Jacobian column.
    """
    x, b = Spatial(), Spatial()
    for t in range(strain.kinds.shape[1]):
        if strain.kinds[segment, t] != 0:
            a, rate, bias, gradient = field(
                strain,
                segment,
                fraction,
                t,
                column,
                mapping,
                q,
                q,
                environment,
                base_dofs,
            )
            for r in range(6):
                weight = J.constant(strain.weights[segment, t, r])
                if r < 3 and strain.angular_scaling != 0:
                    weight = weight / length
                x = accumulate(x, r, a * weight)
                b = accumulate(b, r, gradient * weight)
    return x, b


def seeded(values, directions=None):
    """Pack an FP64 array with a tangent, or reuse an existing jet array.

    Args:
        values: FP64 values or an array already carrying a direction.
        directions: Matching FP64 direction, defaulting to zero.

    Returns:
        Jet array with the original shape and device.
    """
    if values.dtype == J.scalar:
        return values
    out = wp.empty(values.size, dtype=J.scalar, device=values.device)
    if values.size:
        wp.launch(
            seed,
            values.size,
            [
                values.flatten(),
                None if directions is None else directions.flatten(),
                out,
            ],
            device=values.device,
        )
    return out.reshape(values.shape)
