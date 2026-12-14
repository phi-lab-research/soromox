# ruff: noqa: UP018
"""Warp-autodifferentiable GVS dynamics with preserved node histories.

This optional path trades workspace and launches for a valid reverse pass.
Forward kernels keep backward compilation disabled. Recorded launchers live here
so normal execution does not compile the allocating differentiation schedule.

Dynamic loops use Warp's range replay, with nonlinear computations outside
loop-carried temporaries. Cell and joint kernels call shared local-term functions.
The tip-to-base sweep stores a separate composite wrench at each node so
backward replay can read both the child wrench and the local inertia action.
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
    _force_action,
    _load_spatial_vector,
    _motion_action,
    _store_spatial_vector,
    momentum_wrench,
    transport_cell_motion,
    transport_joint_motion,
)
from soromox.execution.warp.common.spatial_inertia import spatial_mass_action
from soromox.execution.warp.gvs._dynamics import _projection_indices
from soromox.execution.warp.gvs.cell import (
    GVSCellTermsData,
    _prepare_affine_cell,
    _write_affine_cell_column,
    cell_terms_at,
    parameterized_cell_column,
    parameterized_cell_terms_at,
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
        points: Number of padded mass points per segment, including any tip.
        root_gravity: Six-vector gravity in the world frame for floating bases,
            otherwise the fixed base frame.
        link_mapping: Padded segment-local to global internal-coordinate map.
        dof_to_segment: Segment of each internal joint or strain coordinate,
            excluding floating base velocities.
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
        composite_wrenches: Subtree wrenches in each node's parent frame
            (nodes excluding the root, 6, Nv + 2). The final columns hold
            the velocity bias and signed gravity wrenches.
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
    dof_to_segment: wp.array[wp.int32]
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
    composite_wrenches: wp.array3d[wp.float64]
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
        result (None): Writes joint.q_internal and joint.v_internal at the selected coordinate.
    """
    q, v = frame.q, frame.v
    offset_q, offset_v = 7, 6
    q_internal, v_internal = frame.joint.q_internal, frame.joint.v_internal
    i = index
    q_internal[0, i] = q[0, offset_q + i]
    v_internal[0, i] = v[0, offset_v + i]


@wp.func
def _gather(frame: _RecordedDynamicsData, index: int):
    """Gather one padded segment-local coordinate and velocity.

    Args:
        frame: One rod's input views, immutable model data and retained output
            workspace.
        index: Flattened (segment, local coordinate) index.

    Returns:
        result (None): Writes cell.q_link and cell.v_link; inactive columns are zero.
    """
    q, v, mapping = frame.q, frame.v, frame.link_mapping
    offset_q = 7 if frame.floating else 0
    offset_v = 6 if frame.floating else 0
    q_link, v_link = frame.cell.q_link, frame.cell.v_link
    segment, local = index // mapping.shape[1], index % mapping.shape[1]
    column = mapping[segment, local]
    x = wp.float64(0.0)
    y = wp.float64(0.0)
    if column >= 0:
        x = q[0, offset_q + column]
        y = v[0, offset_v + column]
    q_link[segment, local] = x
    v_link[segment, local] = y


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
    """Evaluate a single cell column per CUDA thread.

    Args:
        frame: Inputs and retained intermediate arrays for one rod.
        index: Flattened cell and operator column index.

    Returns:
        None. Stores the selected column and its associated motion terms.
    """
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
    """Reuse strain samples and cell operators across all columns on CPU.

    Args:
        frame: Inputs and retained intermediate arrays for one rod.
        index: Flattened segment and cell index.

    Returns:
        None. Writes all motion terms and operator columns for one cell.
    """
    if frame.cell.strain.kinds.shape[0] > 0:
        parameterized_cell_terms_at(frame.cell, index)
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
    # Nodes upstream of this coordinate have identically zero motion.
    start = int(0)
    if index >= base_dofs:
        start = frame.dof_to_segment[index - base_dofs]
    for node_index in range(1, start * (cells + 1) + 1):
        for k in range(6):
            frame.jac[node_index, k, index] = wp.float64(0.0)
    for segment in range(start, frame.joint_nodes.mapping.shape[0]):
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
def _local_wrench(frame: _RecordedDynamicsData, item: int, column: int) -> Vec6d:
    """Load one local inertia action, bias wrench or signed gravity wrench.

    Args:
        frame: Retained dynamics data for one rod.
        item: Mass point index across all segments.
        column: Velocity column or one of the final two force columns.

    Returns:
        Wrench expressed in the mass point's body frame.
    """
    n = frame.v.shape[1]
    wrench = Vec6d()
    for k in range(6):
        if column < n:
            wrench[k] = frame.weighted_jac[item, k, column]
        elif column == n:
            wrench[k] = frame.bias_wrench[item, k]
        else:
            wrench[k] = -frame.gravity_wrench[item, k]
    return wrench


@wp.func
def _accumulate_wrenches(frame: _RecordedDynamicsData, column: int):
    """Sweep one column from the tip to the base, retaining every node.

    Args:
        frame: Local inertia actions, node transforms and retained wrench history.
        column: Velocity column or one of the final two force columns.

    Returns:
        None. Each node writes its composite wrench in its parent frame.
    """
    cells = frame.cell.num_cells[0]
    history = frame.composite_wrenches
    nodes = history.shape[0]
    # Read the child from its own slot. Warp replays this loop during backward.
    for reverse in range(nodes):
        node = nodes - 1 - reverse
        segment = node // (cells + 1)
        cell = node % (cells + 1) - 1
        wrench = Vec6d()
        if reverse > 0:
            for k in range(6):
                wrench[k] = history[node + 1, k, column]
        if cell >= 0 and cell < frame.points:
            wrench += _local_wrench(frame, segment * frame.points + cell, column)
        parent = Vec6d()
        if cell < 0:
            parent = _force_action(frame.joint.adjoint, segment * 6, wrench)
        else:
            parent = _force_action(
                frame.cell.adjoint, (segment * cells + cell) * 6, wrench
            )
        for k in range(6):
            history[node, k, column] = parent[k]


@wp.func
def _project(frame: _RecordedDynamicsData, index: int):
    """Project composite wrenches onto the root, joint and cell tangents.

    Args:
        frame: One rod's retained wrenches, tangent maps and outputs.
        index: Flat index of a mass entry or generalized force component.

    Returns:
        None. Writes one output and its symmetric counterpart where applicable.
    """
    n = frame.v.shape[1]
    # Full sectional and tip inertias have independently differentiable entries.
    # Mirroring their outputs would lose derivatives off the diagonal.
    full = frame.masses.shape[1] == 36
    row = int(0)
    column = int(0)
    if full:
        row, column = index % n, index // n
    else:
        row, column = _projection_indices(n, index)
    offset = 6 if frame.floating else 0
    cells = frame.cell.num_cells[0]
    history = frame.composite_wrenches
    value = wp.float64(0.0)
    if row < offset:
        for k in range(6):
            value += frame.jac[0, k, row] * history[0, k, column]
    else:
        internal = row - offset
        segment = frame.dof_to_segment[internal]
        first = segment * (cells + 1)
        joint = frame.joint_nodes.mapping[segment, internal]
        if joint >= 0:
            for k in range(6):
                value += (
                    frame.joint.tangent_local[segment * 6 + k, joint]
                    * history[first, k, column]
                )
        local = frame.cell_nodes.mapping[segment, internal]
        if local >= 0:
            for reverse in range(cells):
                cell = cells - reverse - 1
                for k in range(6):
                    value += (
                        frame.cell.tangent_local[
                            (segment * cells + cell) * 6 + k, local
                        ]
                        * history[first + 1 + cell, k, column]
                    )
    # Keep these stores here. Replaying a separate writer during backward
    # can overwrite the primal outputs with the replayed loop accumulator.
    if column < n:
        frame.inertia[0, row, column] = value
        if row != column and not full:
            frame.inertia[0, column, row] = value
    elif column == n:
        frame.coriolis[0, row] = value
    else:
        frame.gravity_force[0, row] = value


_STAGES = (
    _internal,
    _gather,
    recorded_joint_terms,
    recorded_cell_terms,
    _root,
    _transport_chain,
    _transport_motion,
    _mass_action,
    _accumulate_wrenches,
    _project,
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
