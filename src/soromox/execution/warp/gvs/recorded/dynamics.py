"""Warp-autodifferentiable GVS dynamics with preserved node histories.

This optional path trades workspace and launches for a valid reverse pass.
Forward kernels keep backward compilation disabled. Recorded launchers live here
so normal execution does not compile the allocating differentiation schedule.

Dynamic loops use Warp's range replay, with nonlinear computations outside
loop-carried temporaries. Cell and joint kernels call shared local-term functions.
Every chain node owns distinct entries for the reverse traversal.
Only model construction converts host arrays; evaluation launches Warp kernels.
"""

from __future__ import annotations

import warp as wp

from soromox.execution.warp.common.floating_base import (
    _root_gravity,
    _root_jacobian_column,
    _root_motion,
    _root_rotation,
)
from soromox.execution.warp.common.joints import JointTermsData, joint_terms_at
from soromox.execution.warp.common.recorded import (
    make_recorded_kernel,
)
from soromox.execution.warp.common.se3 import (
    Vec6d,
)
from soromox.execution.warp.common.spatial import (
    _column_vector,
    _load_spatial_vector,
    _motion_action,
    _store_spatial_vector,
    momentum_wrench,
    transport_cell_motion,
    transport_joint_motion,
)
from soromox.execution.warp.common.spatial_inertia import spatial_mass_action
from soromox.execution.warp.gvs.cell import (
    GVSCellTermsData,
    _prepare_affine_cell,
    _write_affine_cell_column,
    cell_terms_at,
    parameterized_cell_column,
)


@wp.struct
class _NodeTerms:
    """Relative kinematic operators and mappings for retained chain traversal.

    Attributes:
        adjoint: Stacked inverse motion-adjoint matrices (items * 6, 6).
        adjoint_dot: Stacked joint adjoint time derivatives; unused for cells.
        tangent: Relative tangent columns (items * 6, local coordinates).
        tangent_dot: Relative tangent-derivative action on velocity (items * 6, 1).
        relative_velocity: Joint velocity in the parent frame or cell step
            velocity in the child frame (items * 6, 1).
        mapping: Global internal to local coordinate map, indexed by segment;
            negative entries indicate absent coordinates.
    """

    adjoint: wp.array2d[wp.float64]
    adjoint_dot: wp.array2d[wp.float64]
    tangent: wp.array2d[wp.float64]
    mapping: wp.array2d[wp.int32]
    relative_velocity: wp.array2d[wp.float64]
    tangent_dot: wp.array2d[wp.float64]


@wp.func
def _transport_state(
    node: int,
    item: int,
    joint: bool,
    terms: _NodeTerms,
    bias: wp.array2d[wp.float64],
    vel: wp.array2d[wp.float64],
    g: wp.array2d[wp.float64],
):
    """Propagate body velocity, gravity and convective acceleration to one node.

    Args:
        node: Destination node index; node - 1 is the already-written parent.
        item: Flattened joint or cell index into the node terms.
        joint: Whether terms describe a joint rather than a Magnus cell.
        terms: Relative adjoint, tangent and coordinate mapping views for the node.
        bias: Writable (nodes, 6) convective-acceleration history.
        vel: Writable (nodes, 6) body spatial-velocity history.
        g: Writable (nodes, 6) body gravity history.

    Returns:
        result (None): Writes row node of bias, vel and g using the preceding node.
    """
    base = item * 6
    previous_bias = _load_spatial_vector(bias, node - 1)
    previous_velocity = _load_spatial_vector(vel, node - 1)
    previous_gravity = _load_spatial_vector(g, node - 1)
    relative_velocity = _column_vector(terms.relative_velocity, base, 0)
    derivative = _column_vector(terms.tangent_dot, base, 0)
    next_velocity, next_bias = Vec6d(), Vec6d()
    if joint:
        next_velocity, next_bias = transport_joint_motion(
            terms.adjoint,
            terms.adjoint_dot,
            base,
            previous_velocity,
            previous_bias,
            relative_velocity,
            derivative,
        )
    else:
        next_velocity, next_bias = transport_cell_motion(
            terms.adjoint,
            base,
            previous_velocity,
            previous_bias,
            derivative,
            relative_velocity,
        )
    _store_spatial_vector(bias, node, next_bias)
    _store_spatial_vector(vel, node, next_velocity)
    _store_spatial_vector(
        g, node, _motion_action(terms.adjoint, base, previous_gravity)
    )


@wp.func
def _transport_node(
    col: int,
    node: int,
    segment: int,
    item: int,
    base_dofs: int,
    terms: _NodeTerms,
    jac: wp.array3d[wp.float64],
):
    """Propagate one Jacobian column from the preceding node.

    Args:
        col: Generalized velocity column owned by this invocation.
        node: Destination node index; node - 1 is the already-written parent.
        segment: Segment row used to map global coordinates to local basis columns.
        item: Flattened joint or cell index into the node terms.
        base_dofs: Six for a floating base, otherwise zero.
        terms: Relative adjoint, tangent and coordinate mapping views for the node.
        jac: Writable (nodes, 6, velocities) body Jacobian history.

    Returns:
        result (None): Writes jac[node, :, col] using the retained parent column.
    """
    local = -1
    if col >= base_dofs:
        local = terms.mapping[segment, col - base_dofs]
    column = Vec6d()
    for k in range(6):
        column[k] = jac[node - 1, k, col]
        if local >= 0:
            column[k] += terms.tangent[item * 6 + k, local]
    value = _motion_action(terms.adjoint, item * 6, column)
    for row in range(6):
        jac[node, row, col] = value[row]


@wp.struct
class _RecordedDynamicsData:
    """Inputs and retained dynamics workspace for one heterogeneous rod.

    All floating arrays are FP64. Input/model arrays remain unchanged through
    backward; outputs are distinct views owned by the evaluation arena.

    Attributes:
        q: Input configuration (1, Nq).
        v: Input generalized velocity (1, Nv).
        floating: Whether q/v include spatial floating-base coordinates/velocities.
        points: Number of padded interior quadrature points per segment.
        root_gravity: Six-vector gravity in the world frame for floating bases,
            otherwise the fixed base frame.
        link_mapping: Padded segment-local to global internal-coordinate map.
        joint: JointTermsData binding inputs and retained relative joint outputs.
        cell: GVSCellTermsData binding local states and retained relative cell
            outputs.
        joint_nodes: Shared traversal view of joint operators and coordinate
            mappings.
        cell_nodes: Shared traversal view of cell operators and coordinate mappings.
        jac: Writable node Jacobian history (nodes, 6, Nv).
        bias: Writable body convective-acceleration history (nodes, 6).
        velocity: Writable body spatial-velocity history (nodes, 6).
        gravity: Writable body gravity history (nodes, 6).
        masses: Input weighted inertias (items, 6 or 36), with tip items in full
            layout.
        weighted_jac: Retained inertia actions on Jacobian columns (items, 6, Nv).
        bias_wrench: Retained velocity-bias wrenches (items, 6).
        gravity_wrench: Retained weighted gravity vectors (items, 6).
        mass_parts: Writable per-inertia-item contributions (items, Nv, Nv).
        coriolis_parts: Writable velocity-bias contributions (items, Nv).
        gravity_parts: Writable generalized-gravity contributions (items, Nv).
        inertia: Output inertia matrix (1, Nv, Nv).
        coriolis: Output Coriolis-times-velocity (1, Nv).
        gravity_force: Output generalized gravity term (1, Nv).
    """

    q: wp.array2d[wp.float64]
    v: wp.array2d[wp.float64]
    floating: bool
    points: int
    root_gravity: wp.array[wp.float64]
    link_mapping: wp.array2d[wp.int32]
    joint: JointTermsData
    cell: GVSCellTermsData
    joint_nodes: _NodeTerms
    cell_nodes: _NodeTerms
    jac: wp.array3d[wp.float64]
    bias: wp.array2d[wp.float64]
    velocity: wp.array2d[wp.float64]
    gravity: wp.array2d[wp.float64]
    masses: wp.array2d[wp.float64]
    weighted_jac: wp.array3d[wp.float64]
    bias_wrench: wp.array2d[wp.float64]
    gravity_wrench: wp.array2d[wp.float64]
    mass_parts: wp.array3d[wp.float64]
    coriolis_parts: wp.array2d[wp.float64]
    gravity_parts: wp.array2d[wp.float64]
    inertia: wp.array3d[wp.float64]
    coriolis: wp.array2d[wp.float64]
    gravity_force: wp.array2d[wp.float64]


@wp.func
def _internal(frame: _RecordedDynamicsData, index: int):
    """Extract internal coordinates and velocities from a floating state.

    Args:
        frame: One rod's input views, immutable model data and retained output
            workspace.
        index: Internal coordinate index.

    Returns:
        result (None): Writes joint.q and joint.qd at the selected coordinate.
    """
    q, v = frame.q, frame.v
    offset_q, offset_v = 7, 6
    qi, vi = frame.joint.q, frame.joint.qd
    i = index
    qi[0, i] = q[0, offset_q + i]
    vi[0, i] = v[0, offset_v + i]


@wp.func
def _gather(frame: _RecordedDynamicsData, index: int):
    """Gather one padded segment-local coordinate and velocity.

    Args:
        frame: One rod's input views, immutable model data and retained output
            workspace.
        index: Flattened (segment, local coordinate) index.

    Returns:
        result (None): Writes cell.q_link and cell.qd_link; inactive columns are zero.
    """
    q, v, mapping = frame.q, frame.v, frame.link_mapping
    offset_q = 7 if frame.floating else 0
    offset_v = 6 if frame.floating else 0
    ql, vl = frame.cell.q_link, frame.cell.qd_link
    segment, local = index // mapping.shape[1], index % mapping.shape[1]
    column = mapping[segment, local]
    x = wp.float64(0.0)
    y = wp.float64(0.0)
    if column >= 0:
        x = q[0, offset_q + column]
        y = v[0, offset_v + column]
    ql[segment, local] = x
    vl[segment, local] = y


@wp.func
def recorded_joint_terms(frame: _RecordedDynamicsData, index: int):
    """Evaluate the joint operators for one segment.

    Args:
        frame: One rod's input views, immutable model data and retained output
            workspace.
        index: Segment index.

    Returns:
        result (None): Writes joint adjoint, adjoint derivative, local tangent and velocity
            terms.
    """
    joint_terms_at(frame.joint, index)


@wp.func
def recorded_cell_terms(frame: _RecordedDynamicsData, index: int):
    """Distribute columns over CUDA threads or evaluate a nonlinear cell column."""
    data = frame.cell
    columns = wp.max(6, data.q_link.shape[1])
    item, column = index // columns, index % columns
    if data.strain.kinds.shape[0] > 0:
        parameterized_cell_column(data, item, column)
    else:
        cell, segment, state = _prepare_affine_cell(data, item)
        _write_affine_cell_column(data, item, column, cell, segment, state)


@wp.func(module="unique")
def _cpu_cell_terms(frame: _RecordedDynamicsData, index: int):
    """Reuse the fixed basis operators across all columns on CPU."""
    if frame.cell.strain.kinds.shape[0] > 0:
        recorded_cell_terms(frame, index)
    else:
        cell_terms_at(frame.cell, index, 0, 1)


@wp.func
def _root(frame: _RecordedDynamicsData, index: int):
    """Initialize a rod's root using one quaternion rotation and body-motion action.

    Args:
        frame: Rod inputs and retained Jacobian, velocity, gravity and bias histories.
        index: Unused work index; the schedule launches one item per rod.

    Returns:
        result (None): Writes the complete root history. Floating roots rotate
            world-frame velocities and gravity and include the rotating-frame bias.
    """
    rotation = wp.mat33d()
    velocity = Vec6d()
    bias = Vec6d()
    gravity = Vec6d()
    if frame.floating:
        rotation = _root_rotation(frame.q, 0)
        velocity, bias = _root_motion(rotation, frame.v, 0)
        gravity = _root_gravity(rotation, frame.root_gravity)
    else:
        for row in range(6):
            gravity[row] = frame.root_gravity[row]
    for column in range(frame.v.shape[1]):
        values = _root_jacobian_column(rotation, column)
        for row in range(6):
            frame.jac[0, row, column] = values[row]
    for row in range(6):
        frame.velocity[0, row] = velocity[row]
        frame.gravity[0, row] = gravity[row]
        frame.bias[0, row] = bias[row]


@wp.func
def _transport_chain(frame: _RecordedDynamicsData, index: int):
    """Traverse the chain for one independent Jacobian column.

    Args:
        frame: Rod descriptors containing relative operators and retained history.
        index: Generalized velocity column owned by this work item.

    Returns:
        result (None): Writes the complete Jacobian column history.
    """
    cells = frame.cell.num_cells[0]
    base_dofs = 6 if frame.floating else 0
    for segment in range(frame.joint_nodes.mapping.shape[0]):
        node = segment * (cells + 1) + 1
        _transport_node(
            index, node, segment, segment, base_dofs, frame.joint_nodes, frame.jac
        )
        for cell in range(cells):
            _transport_node(
                index,
                node + cell + 1,
                segment,
                segment * cells + cell,
                base_dofs,
                frame.cell_nodes,
                frame.jac,
            )


@wp.func
def _transport_motion(frame: _RecordedDynamicsData, index: int):
    """Traverse body motion separately from the independent Jacobian columns.

    Args:
        frame: Rod descriptors containing relative operators and retained history.
        index: Unused work index; the schedule launches one work item per rod.

    Returns:
        result (None): Writes body velocity, convective acceleration and gravity
            histories without imposing their register requirements on column threads.
    """
    cells = frame.cell.num_cells[0]
    for segment in range(frame.joint_nodes.mapping.shape[0]):
        node = segment * (cells + 1) + 1
        _transport_state(
            node,
            segment,
            True,
            frame.joint_nodes,
            frame.bias,
            frame.velocity,
            frame.gravity,
        )
        for cell in range(cells):
            _transport_state(
                node + cell + 1,
                segment * cells + cell,
                False,
                frame.cell_nodes,
                frame.bias,
                frame.velocity,
                frame.gravity,
            )


@wp.func
def _mass_action(frame: _RecordedDynamicsData, index: int):
    """Apply each spatial inertia once per Jacobian column and body state.

    Args:
        frame: Rod inputs and retained node and projection workspace.
        index: Flattened (inertia item, velocity column) index.

    Returns:
        result (None): Writes weighted Jacobian columns; column zero also writes
            velocity-bias and gravity wrenches for reuse by every projection row.
    """
    n = frame.v.shape[1]
    item, col = index // n, index % n
    node = (
        (item // frame.points) * (frame.cell.num_cells[0] + 1) + item % frame.points + 2
    )
    column = Vec6d()
    velocity = Vec6d()
    acceleration = Vec6d()
    gravity = Vec6d()
    for r in range(6):
        column[r] = frame.jac[node, r, col]
        if col == 0:
            velocity[r] = frame.velocity[node, r]
            acceleration[r] = frame.bias[node, r]
            gravity[r] = frame.gravity[node, r]
    weighted = spatial_mass_action(frame.masses, item, column)
    for r in range(6):
        frame.weighted_jac[item, r, col] = weighted[r]
    if col == 0:
        momentum = spatial_mass_action(frame.masses, item, velocity)
        wrench = spatial_mass_action(
            frame.masses, item, acceleration
        ) + momentum_wrench(velocity, momentum)
        gravity_wrench = spatial_mass_action(frame.masses, item, gravity)
        for r in range(6):
            frame.bias_wrench[item, r] = wrench[r]
            frame.gravity_wrench[item, r] = gravity_wrench[r]


@wp.func
def _project(frame: _RecordedDynamicsData, index: int):
    """Project retained spatial inertia actions onto generalized coordinates.

    Args:
        frame: One rod's node Jacobians, weighted columns and retained outputs.
        index: Flattened (inertia item, velocity row, velocity column) index.

    Returns:
        result (None): Writes mass_parts; column zero also writes coriolis_parts
            and gravity_parts using the shared body wrenches.
    """
    n = frame.v.shape[1]
    item, i, j = index // (n * n), (index // n) % n, index % n
    node = (
        (item // frame.points) * (frame.cell.num_cells[0] + 1) + item % frame.points + 2
    )
    mass = wp.float64(0.0)
    c = wp.float64(0.0)
    grav = wp.float64(0.0)
    for r in range(6):
        column = frame.jac[node, r, i]
        mass += column * frame.weighted_jac[item, r, j]
        if j == 0:
            c += column * frame.bias_wrench[item, r]
            grav -= column * frame.gravity_wrench[item, r]
    frame.mass_parts[item, i, j] = mass
    if j == 0:
        frame.coriolis_parts[item, i] = c
        frame.gravity_parts[item, i] = grav


@wp.func
def _reduce(frame: _RecordedDynamicsData, index: int):
    """Sum retained inertia contributions into the final dynamics terms.

    Args:
        frame: One rod's input views, immutable model data and retained output
            workspace.
        index: Flattened (velocity row, velocity column) index.

    Returns:
        result (None): Writes inertia; column zero also writes coriolis and gravity_force.
    """
    m, c, g = frame.mass_parts, frame.coriolis_parts, frame.gravity_parts
    inertia, coriolis, gravity = frame.inertia, frame.coriolis, frame.gravity_force
    i, j = index // frame.v.shape[1], index % frame.v.shape[1]
    total = wp.float64(0.0)
    ct = wp.float64(0.0)
    gt = wp.float64(0.0)
    for point in range(m.shape[0]):
        total += m[point, i, j]
        if j == 0:
            ct += c[point, i]
            gt += g[point, i]
    inertia[0, i, j] = total
    if j == 0:
        coriolis[0, i] = ct
        gravity[0, i] = gt


_STAGES = (
    _internal,
    _gather,
    recorded_joint_terms,
    recorded_cell_terms,
    _root,
    _transport_chain,
    _transport_motion,
    _mass_action,
    _project,
    _reduce,
)
_KERNELS = tuple(
    make_recorded_kernel(function, _RecordedDynamicsData) for function in _STAGES
)
_CPU_KERNELS = tuple(
    make_recorded_kernel(_cpu_cell_terms, _RecordedDynamicsData)
    if stage is recorded_cell_terms
    else kernel
    for stage, kernel in zip(_STAGES, _KERNELS, strict=True)
)
