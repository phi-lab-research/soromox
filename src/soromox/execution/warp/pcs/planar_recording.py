"""Record PlanarPCS rods with SE(2) motion and composite body inertia."""

import numpy as np
import warp as wp

from ..common.buffers import array
from ..common.se2 import _constant_strain_operators, planar_pose_step
from ..common.so2 import _rotate_vector_transpose, _rotation_matrix
from .operands import dynamics_operands
from .serial_chain import _planar_point_motion


@wp.func
def _momentum_bias(velocity: wp.vec3d, momentum: wp.vec3d):
    """Compute the planar velocity product in body coordinates.

    Args:
        velocity: Body twist in angular, x, y order.
        momentum: Weighted body momentum.

    Returns:
        The negative transpose of the twist bracket applied to momentum.
    """
    return wp.vec3d(
        velocity[1] * momentum[2] - velocity[2] * momentum[1],
        -velocity[0] * momentum[2],
        velocity[0] * momentum[1],
    )


@wp.func_grad(_momentum_bias)
def _momentum_bias_grad(velocity: wp.vec3d, momentum: wp.vec3d, adj_result: wp.vec3d):
    """Apply the transpose of the planar velocity product derivative.

    Args:
        velocity: Body twist.
        momentum: Weighted body momentum.
        adj_result: Incoming wrench cotangent.

    Returns:
        None. Adds the twist and momentum cotangents to Warp's adjoints.
    """
    wp.adjoint[velocity] += wp.vec3d(
        adj_result[2] * momentum[1] - adj_result[1] * momentum[2],
        adj_result[0] * momentum[2],
        -adj_result[0] * momentum[1],
    )
    wp.adjoint[momentum] += wp.vec3d(
        wp.float64(0.0),
        adj_result[2] * velocity[0] - adj_result[0] * velocity[2],
        adj_result[0] * velocity[1] - adj_result[1] * velocity[0],
    )


@wp.kernel
def _segment_motion(
    q: wp.array2d[wp.float64],
    v: wp.array2d[wp.float64],
    indices: wp.array2d[wp.int32],
    scales: wp.array2d[wp.float64],
    reference: wp.array[wp.vec3d],
    points: wp.array2d[wp.float64],
    eps: wp.array[wp.float64],
    base: wp.array[wp.vec3d],
    gravity: wp.array[wp.vec3d],
    strain: wp.array2d[wp.vec3d],
    rate: wp.array2d[wp.vec3d],
    poses: wp.array2d[wp.vec3d],
    velocities: wp.array2d[wp.vec3d],
    accelerations: wp.array2d[wp.vec3d],
    weights: wp.array2d[wp.vec3d],
    transforms: wp.array2d[wp.mat33d],
    tangents: wp.array2d[wp.mat33d],
):
    """Propagate the motion at segment boundaries in order from the mount.

    Args:
        q: Generalized configurations.
        v: Generalized velocities.
        indices: Active coordinate per strain component, or minus one.
        scales: Basis scales for each component.
        reference: Reference strain of each segment.
        points: Quadrature distances followed by each tip distance.
        eps: Exponential and tangent tolerances.
        base: Fixed mount pose or None for a floating base.
        gravity: Gravity in the fixed mount frame or the floating base world frame.
        strain: Output segment strains.
        rate: Output segment strain rates.
        poses: Output boundary poses with unwrapped angles.
        velocities: Output boundary body velocities.
        accelerations: Output boundary bias accelerations.
        weights: Output boundary gravity accelerations.
        transforms: Output inverse tip adjoints.
        tangents: Output tip tangents with respect to full segment strain.

    Returns:
        None. Writes one set of boundary data for each batch row.
    """
    e = wp.tid()
    if base:
        poses[e, 0] = base[0]
        velocities[e, 0] = wp.vec3d()
        accelerations[e, 0] = wp.vec3d()
        weights[e, 0] = gravity[0]
    else:
        # The floating base uses world velocities. Differentiate the inverse
        # rotation as well when expressing zero world acceleration in the body.
        theta = q[e, 0]
        omega = v[e, 0]
        linear = _rotate_vector_transpose(theta, wp.vec2d(v[e, 1], v[e, 2]))
        g = _rotate_vector_transpose(theta, wp.vec2d(gravity[0][1], gravity[0][2]))
        poses[e, 0] = wp.vec3d(theta, q[e, 1], q[e, 2])
        velocities[e, 0] = wp.vec3d(omega, linear[0], linear[1])
        accelerations[e, 0] = wp.vec3d(
            wp.float64(0.0), omega * linear[1], -omega * linear[0]
        )
        weights[e, 0] = wp.vec3d(gravity[0][0], g[0], g[1])
    for i in range(indices.shape[0]):
        xi = reference[i]
        xid = wp.vec3d()
        for k in range(3):
            col = indices[i, k]
            if col >= 0:
                xi[k] += scales[i, k] * q[e, col]
                xid[k] = scales[i, k] * v[e, col]
        strain[e, i] = xi
        rate[e, i] = xid
        s = points[i, points.shape[1] - 1]
        start = poses[e, i]
        poses[e, i + 1] = planar_pose_step(start[0], start[1], start[2], xi, s, eps[0])
        transform, tangent, vel, acc = _planar_point_motion(
            xi, xid, s, velocities[e, i], accelerations[e, i], eps[0], eps[1]
        )
        velocities[e, i + 1] = vel
        accelerations[e, i + 1] = acc
        weights[e, i + 1] = transform * weights[e, i]
        transforms[e, i] = transform
        tangents[e, i] = tangent


@wp.func
def _column(
    indices: wp.array2d[wp.int32],
    scales: wp.array2d[wp.float64],
    segment: int,
    column: int,
    transform: wp.mat33d,
    tangent: wp.mat33d,
    parent: wp.vec3d,
):
    """Transport a body Jacobian column and add its local strain contribution.

    Args:
        indices: Active coordinate map.
        scales: Coordinate scales.
        segment: Current segment index.
        column: Generalized velocity index.
        transform: Inverse adjoint from the segment entrance.
        tangent: Local body twist per unit strain rate.
        parent: Body column at the entrance.

    Returns:
        The body Jacobian column at the evaluation point.
    """
    value = transform * parent
    for k in range(3):
        if indices[segment, k] == column:
            value += scales[segment, k] * wp.vec3d(
                tangent[0, k], tangent[1, k], tangent[2, k]
            )
    return value


@wp.kernel
def _boundary_columns(
    poses: wp.array2d[wp.vec3d],
    indices: wp.array2d[wp.int32],
    scales: wp.array2d[wp.float64],
    transforms: wp.array2d[wp.mat33d],
    tangents: wp.array2d[wp.mat33d],
    columns: wp.array3d[wp.vec3d],
):
    """Compute the entrance Jacobians in parallel over velocity coordinates.

    Args:
        poses: Boundary poses for a floating base, otherwise None.
        indices: Active coordinate map.
        scales: Coordinate scales.
        transforms: Inverse tip adjoints.
        tangents: Tip strain tangents.
        columns: Output body columns indexed by batch, segment and coordinate.

    Returns:
        None. Writes one column at all segment entrances.
    """
    e, col = wp.tid()
    if poses and col < 3:
        axis = wp.vec3d()
        axis[col] = wp.float64(1.0)
        linear = _rotate_vector_transpose(poses[e, 0][0], wp.vec2d(axis[1], axis[2]))
        columns[e, 0, col] = wp.vec3d(axis[0], linear[0], linear[1])
    else:
        columns[e, 0, col] = wp.vec3d()
    for i in range(indices.shape[0] - 1):
        columns[e, i + 1, col] = _column(
            indices,
            scales,
            i,
            col,
            transforms[e, i],
            tangents[e, i],
            columns[e, i, col],
        )


@wp.kernel
def _integrate(
    points: wp.array2d[wp.float64],
    masses: wp.array2d[wp.mat33d],
    eps: wp.array[wp.float64],
    strain: wp.array2d[wp.vec3d],
    rate: wp.array2d[wp.vec3d],
    velocities: wp.array2d[wp.vec3d],
    accelerations: wp.array2d[wp.vec3d],
    weights: wp.array2d[wp.vec3d],
    parent_mass: wp.array2d[wp.mat33d],
    cross_mass: wp.array2d[wp.mat33d],
    local_mass: wp.array2d[wp.mat33d],
    parent_bias: wp.array2d[wp.vec3d],
    local_bias: wp.array2d[wp.vec3d],
    parent_gravity: wp.array2d[wp.vec3d],
    local_gravity: wp.array2d[wp.vec3d],
):
    """Integrate each segment before coupling it to its descendants.

    Args:
        points: Quadrature and tip distances.
        masses: Weighted inertia matrices including any tip mass.
        eps: Exponential and tangent tolerances.
        strain: Segment strains.
        rate: Segment strain rates.
        velocities: Boundary velocities.
        accelerations: Boundary bias accelerations.
        weights: Boundary gravity accelerations.
        parent_mass: Output inertia in the entrance twist coordinates.
        cross_mass: Output coupling of entrance twist and strain rate.
        local_mass: Output inertia in strain coordinates.
        parent_bias: Output velocity bias wrench at the entrance.
        local_bias: Output bias in strain coordinates.
        parent_gravity: Output gravity wrench at the entrance.
        local_gravity: Output gravity in strain coordinates.

    Returns:
        None. Stores three inertia blocks and two pairs of generalized forces.
    """
    e, i = wp.tid()
    entrance_inertia = wp.mat33d()
    coupling = wp.mat33d()
    strain_inertia = wp.mat33d()
    entrance_bias = wp.vec3d()
    strain_bias = wp.vec3d()
    entrance_gravity = wp.vec3d()
    strain_gravity = wp.vec3d()
    for p in range(masses.shape[1]):
        transform, tangent, vel, acc = _planar_point_motion(
            strain[e, i],
            rate[e, i],
            points[i, p],
            velocities[e, i],
            accelerations[e, i],
            eps[0],
            eps[1],
        )
        m = masses[i, p]
        mt = m * transform
        ms = m * tangent
        wrench = m * acc + _momentum_bias(vel, m * vel)
        weight = mt * weights[e, i]
        entrance_inertia += wp.transpose(transform) * mt
        coupling += wp.transpose(transform) * ms
        strain_inertia += wp.transpose(tangent) * ms
        entrance_bias += wp.transpose(transform) * wrench
        strain_bias += wp.transpose(tangent) * wrench
        entrance_gravity -= wp.transpose(transform) * weight
        strain_gravity -= wp.transpose(tangent) * weight
    parent_mass[e, i] = entrance_inertia
    cross_mass[e, i] = coupling
    local_mass[e, i] = strain_inertia
    parent_bias[e, i] = entrance_bias
    local_bias[e, i] = strain_bias
    parent_gravity[e, i] = entrance_gravity
    local_gravity[e, i] = strain_gravity


@wp.kernel
def _composite(
    columns: wp.array3d[wp.vec3d],
    indices: wp.array2d[wp.int32],
    scales: wp.array2d[wp.float64],
    transforms: wp.array2d[wp.mat33d],
    tangents: wp.array2d[wp.mat33d],
    parent_mass: wp.array2d[wp.mat33d],
    cross_mass: wp.array2d[wp.mat33d],
    local_mass: wp.array2d[wp.mat33d],
    parent_bias: wp.array2d[wp.vec3d],
    local_bias: wp.array2d[wp.vec3d],
    parent_gravity: wp.array2d[wp.vec3d],
    local_gravity: wp.array2d[wp.vec3d],
    composite_mass: wp.array2d[wp.mat33d],
    composite_bias: wp.array2d[wp.vec3d],
    composite_gravity: wp.array2d[wp.vec3d],
    coupling: wp.array2d[wp.mat33d],
    diagonal: wp.array2d[wp.mat33d],
    bias: wp.array2d[wp.float64],
    gravity: wp.array2d[wp.float64],
):
    """Fold descendant inertia and wrenches into each segment from tip to base.

    Args:
        columns: Body Jacobians for a floating base, otherwise None.
        indices: Active coordinate indices.
        scales: Coordinate scales.
        transforms: Inverse tip adjoints.
        tangents: Tip strain tangents.
        parent_mass: Entrance inertia.
        cross_mass: Entrance and strain coupling.
        local_mass: Strain inertia.
        parent_bias: Entrance velocity bias.
        local_bias: Local velocity bias.
        parent_gravity: Entrance gravity wrench.
        local_gravity: Local gravity contribution.
        composite_mass: Output subtree inertia at each boundary.
        composite_bias: Output subtree bias wrench.
        composite_gravity: Output subtree gravity wrench.
        coupling: Output subtree coupling of entrance twist and strain rate.
        diagonal: Output subtree inertia in strain coordinates.
        bias: Output generalized velocity bias.
        gravity: Output generalized gravity.

    Returns:
        None. Writes the composite quantities and projects both force vectors.
    """
    e = wp.tid()
    count = indices.shape[0]
    composite_mass[e, count] = wp.mat33d()
    composite_bias[e, count] = wp.vec3d()
    composite_gravity[e, count] = wp.vec3d()
    for reverse in range(count):
        i = count - reverse - 1
        transform = transforms[e, i]
        tangent = tangents[e, i]
        mass = composite_mass[e, i + 1]
        force = composite_bias[e, i + 1]
        weight = composite_gravity[e, i + 1]
        composite_mass[e, i] = parent_mass[e, i] + wp.transpose(transform) * (
            mass * transform
        )
        composite_bias[e, i] = parent_bias[e, i] + wp.transpose(transform) * force
        composite_gravity[e, i] = (
            parent_gravity[e, i] + wp.transpose(transform) * weight
        )
        coupling[e, i] = cross_mass[e, i] + wp.transpose(transform) * (mass * tangent)
        diagonal[e, i] = local_mass[e, i] + wp.transpose(tangent) * (mass * tangent)
        velocity_force = local_bias[e, i] + wp.transpose(tangent) * force
        gravity_force = local_gravity[e, i] + wp.transpose(tangent) * weight
        for k in range(3):
            column = indices[i, k]
            if column >= 0:
                bias[e, column] = scales[i, k] * velocity_force[k]
                gravity[e, column] = scales[i, k] * gravity_force[k]

    if columns:
        for col in range(3):
            bias[e, col] = wp.dot(columns[e, 0, col], composite_bias[e, 0])
            gravity[e, col] = wp.dot(columns[e, 0, col], composite_gravity[e, 0])


@wp.kernel
def _project(
    composite: wp.array2d[wp.mat33d],
    active: wp.array[wp.vec2i],
    scales: wp.array2d[wp.float64],
    columns: wp.array3d[wp.vec3d],
    coupling: wp.array2d[wp.mat33d],
    diagonal: wp.array2d[wp.mat33d],
    inertia: wp.array3d[wp.float64],
):
    """Project one pair of active coordinates and write both symmetric entries.

    Args:
        composite: Subtree inertia at each boundary.
        active: Segment and strain component, or a negative segment for the base.
        scales: Active basis scales.
        columns: Segment entrance body Jacobians.
        coupling: Entrance and strain coupling including descendants.
        diagonal: Strain inertia including descendants.
        inertia: Output generalized inertia.

    Returns:
        None. Each unordered pair is written once.
    """
    e, row, col = wp.tid()
    if row <= col:
        left = active[row]
        right = active[col]
        i = right[0]
        k = right[1]
        if i < 0:
            entry = wp.dot(columns[e, 0, row], composite[e, 0] * columns[e, 0, col])
        else:
            block = coupling[e, i]
            value = wp.dot(
                columns[e, i, row], wp.vec3d(block[0, k], block[1, k], block[2, k])
            )
            if left[0] == i:
                value = scales[i, left[1]] * diagonal[e, i][left[1], k]
            entry = value * scales[i, k]
        inertia[e, row, col] = entry
        if row != col:
            inertia[e, col, row] = entry


@wp.kernel
def _samples(
    indices: wp.array2d[wp.int32],
    scales: wp.array2d[wp.float64],
    eps: wp.array[wp.float64],
    segments: wp.array[wp.int32],
    s: wp.array[wp.float64],
    strain: wp.array2d[wp.vec3d],
    boundaries: wp.array2d[wp.vec3d],
    columns: wp.array3d[wp.vec3d],
    poses: wp.array3d[wp.float64],
    jacobians: wp.array4d[wp.float64],
):
    """Evaluate a material point from its retained segment entrance.

    Args:
        indices: Active coordinate indices.
        scales: Basis scales.
        eps: Exponential and tangent tolerances.
        segments: Segment index for each sample.
        s: Segment distances in meters.
        strain: Recorded segment strains.
        boundaries: World poses of segment boundaries.
        columns: Body Jacobians at the segment entrances.
        poses: Output poses in angle, x, y order.
        jacobians: Optional output inertial Jacobians.

    Returns:
        None. Writes one pose and its requested velocity columns.
    """
    e, sample = wp.tid()
    i = segments[sample]
    start = boundaries[e, i]
    xi = strain[e, i]
    pose = planar_pose_step(start[0], start[1], start[2], xi, s[sample], eps[0])
    for k in range(3):
        poses[e, sample, k] = pose[k]
    if jacobians.shape[3] > 0:
        transform, tangent, _, _ = _constant_strain_operators(
            xi, wp.vec3d(), s[sample], eps[0], eps[1]
        )
        rotation = _rotation_matrix(pose[0])
        for col in range(columns.shape[2]):
            body = _column(
                indices, scales, i, col, transform, tangent, columns[e, i, col]
            )
            linear = rotation * wp.vec2d(body[1], body[2])
            jacobians[e, sample, 0, col] = body[0]
            jacobians[e, sample, 1, col] = linear[0]
            jacobians[e, sample, 2, col] = linear[1]


class PlanarRecording:
    """Shared SE(2) constants for planar state derivatives."""

    def __init__(self, model, device):
        """Build body inertia matrices and active coordinate maps.

        Args:
            model: Fixed or floating PlanarPCS model.
            device: Warp device for constants and recordings.

        Returns:
            None. Stores the constant arrays shared by all batch rows.
        """
        op = dynamics_operands(model, device)
        self.device = device
        self.floating = model.floating_base
        self.count = op.num_segments
        self.ends = np.cumsum(np.asarray(model.L))
        indices = np.asarray(op.active_strain_indices)
        if self.floating:
            indices = np.where(indices >= 0, indices + 3, indices)
        self.indices = array(indices, device)
        active = np.full((model.num_velocities, 2), -1, dtype=np.int32)
        active[indices[indices >= 0]] = np.argwhere(indices >= 0)
        self.active = wp.array(active, dtype=wp.vec2i, device=device)
        self.scales = array(op.active_strain_scales, device)
        self.points = array(op.local_points, device)
        self.eps = array([op.global_eps, op.tangent_eps], device)
        self.reference = wp.array(
            np.asarray(op.reference_strain).reshape(-1, 3),
            dtype=wp.vec3d,
            device=device,
        )
        self.gravity = wp.array(
            np.asarray(op.gravity_world if self.floating else op.gravity_base).reshape(
                1, 3
            ),
            dtype=wp.vec3d,
            device=device,
        )
        self.base = (
            None
            if self.floating
            else wp.array(
                np.asarray(model.fixed_base_pose).reshape(1, 3),
                dtype=wp.vec3d,
                device=device,
            )
        )
        masses = np.asarray(op.weighted_inertias)
        if masses.shape[-1] == 3:
            masses = masses[..., None] * np.eye(3)
        self.masses = wp.array(
            masses.reshape(self.count, -1, 3, 3), dtype=wp.mat33d, device=device
        )

    def _empty(self, shape, dtype=wp.float64):
        """Allocate an output with independent primal and adjoint storage.

        Args:
            shape: Logical array dimensions.
            dtype: Scalar, vector or matrix type.

        Returns:
            A differentiable Warp array on the recording device.
        """
        return wp.empty(shape, dtype=dtype, device=self.device, requires_grad=True)

    def record(self, q, v):
        """Record body motion, inertia integration and generalized forces.

        Args:
            q: Dense generalized configurations.
            v: Dense generalized velocities.

        Returns:
            Three dynamics arrays and the segment data required for sampling.
        """
        batch, width = q.shape
        segments = (batch, self.count)
        boundaries = (batch, self.count + 1)
        strain, rate = (self._empty(segments, wp.vec3d) for _ in range(2))
        poses, velocities, accelerations, weights = (
            self._empty(boundaries, wp.vec3d) for _ in range(4)
        )
        transforms, tangents = (self._empty(segments, wp.mat33d) for _ in range(2))
        wp.launch(
            _segment_motion,
            batch,
            inputs=[
                q,
                v,
                self.indices,
                self.scales,
                self.reference,
                self.points,
                self.eps,
                self.base,
                self.gravity,
            ],
            outputs=[
                strain,
                rate,
                poses,
                velocities,
                accelerations,
                weights,
                transforms,
                tangents,
            ],
            device=self.device,
        )
        columns = self._empty((*segments, width), wp.vec3d)
        wp.launch(
            _boundary_columns,
            (batch, width),
            inputs=[
                poses if self.floating else None,
                self.indices,
                self.scales,
                transforms,
                tangents,
            ],
            outputs=[columns],
            device=self.device,
        )
        blocks = [self._empty(segments, wp.mat33d) for _ in range(3)]
        forces = [self._empty(segments, wp.vec3d) for _ in range(4)]
        wp.launch(
            _integrate,
            segments,
            inputs=[
                self.points,
                self.masses,
                self.eps,
                strain,
                rate,
                velocities,
                accelerations,
                weights,
            ],
            outputs=[*blocks, *forces],
            device=self.device,
        )
        composite = [
            self._empty(boundaries, dtype) for dtype in (wp.mat33d, wp.vec3d, wp.vec3d)
        ]
        coupling, diagonal = (self._empty(segments, wp.mat33d) for _ in range(2))
        inertia = self._empty((batch, width, width))
        bias, gravity = self._empty(v.shape), self._empty(v.shape)
        wp.launch(
            _composite,
            batch,
            inputs=[
                columns if self.floating else None,
                self.indices,
                self.scales,
                transforms,
                tangents,
                *blocks,
                *forces,
            ],
            outputs=[*composite, coupling, diagonal, bias, gravity],
            device=self.device,
        )
        wp.launch(
            _project,
            inertia.shape,
            inputs=[
                composite[0],
                self.active,
                self.scales,
                columns,
                coupling,
                diagonal,
            ],
            outputs=[inertia],
            device=self.device,
        )
        return (inertia, bias, gravity), (strain, poses, columns)

    def locations(self, s):
        """Locate material samples with segment boundaries assigned to the left.

        Args:
            s: Reference distances from the base in meters.

        Returns:
            Device arrays of segment indices and distances from their entrances.
        """
        indices = np.minimum(np.searchsorted(self.ends, s, side="left"), self.count - 1)
        local = np.asarray(s) - np.r_[0.0, self.ends[:-1]][indices]
        return array(indices, self.device), array(local, self.device)

    def sample(self, nodes, locations, *, pose_only):
        """Record planar samples on the same tape as their boundary states.

        Args:
            nodes: Strains, boundary poses and entrance Jacobian columns.
            locations: Segment indices and physical distances within those segments.
            pose_only: Omit Jacobian storage and evaluation.

        Returns:
            World pose array and the inertial Jacobian array or None.
        """
        batch, _, width = nodes[2].shape
        shape = (batch, locations[0].size)
        poses = self._empty((*shape, 3))
        jacobians = None if pose_only else self._empty((*shape, 3, width))
        wp.launch(
            _samples,
            shape,
            inputs=[self.indices, self.scales, self.eps, *locations, *nodes],
            outputs=[poses, jacobians],
            device=self.device,
        )
        return poses, jacobians
