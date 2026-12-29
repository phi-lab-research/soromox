"""Build local motions, reactions and block elimination in traversal order."""

from collections.abc import Callable
from dataclasses import replace

import numpy as np

from ....mechanics import layout, traversal
from ....mechanics.blocks import elimination_schedule
from ....mechanics.coordinate_impedance import CoordinateImpedanceDecomposition
from ...math.expressions import ExpressionGraph, cross, linear_algebra
from ...math.expressions.graph import Scalar
from ...math.expressions.spatial import left_jacobian_columns, skew_matrix
from .assembly import (
    eval_armature_and_passive_terms,
    eval_effective_inertia_correction,
    eval_mass_site,
)
from .kinematics import eval_relative_motion


def _spatial_inertia(
    position: np.ndarray, mass: Scalar, tensor: np.ndarray
) -> np.ndarray:
    """Shift the central inertia to the world origin for block projection.

    Args:
        position: Center of mass in world coordinates.
        mass: Sample or body mass.
        tensor: Rotational inertia at the center in world axes.

    Returns:
        Symmetric spatial inertia in angular, linear order.
    """
    skew = skew_matrix(position)
    moment = skew * mass
    inertia = np.zeros((6, 6), object)
    inertia[:3, :3] = tensor + skew.T @ moment
    inertia[:3, 3:] = moment
    inertia[3:, :3] = moment.T
    np.fill_diagonal(inertia[3:, 3:], mass)
    return inertia


def record_block_elimination(
    motion_traversal: traversal.Traversal,
    columns: dict[int, np.ndarray],
    sites: list[tuple[np.ndarray, Scalar, np.ndarray]],
    joint_armature: np.ndarray,
    rhs: np.ndarray,
    step_matrix: Callable[[slice], np.ndarray] | None = None,
) -> np.ndarray:
    """Record block elimination explicitly for the autodiff policy.

    Args:
        motion_traversal: Traversal in parent order.
        columns: World motion columns of each local increment.
        sites: Mass centers, masses and tensors in world axes.
        joint_armature: Diagonal joint inertia.
        rhs: Local net effort followed by optional impedance directions.
        step_matrix: Optional implicit correction per local coordinate block.

    Returns:
        Acceleration and optional responses to the impedance directions.
    """
    schedule = elimination_schedule(motion_traversal)
    # Motion columns accumulate within a cell and across clipped cells that
    # share an entrance. Fixed transforms preserve world screws.
    for node, previous, shift, width in schedule.prefixes:
        old = columns[previous]
        merged = np.zeros((6, max(old.shape[1], shift + width)), object)
        merged[:, : old.shape[1]] = old
        merged[:, shift : shift + width] += columns[node]
        columns[node] = merged
    # The schedule is topological. Record each child before its parent,
    # once per instruction sequence, independently of the number of worlds.
    condensed = {}
    recovery = {}
    for i in reversed(range(len(schedule.blocks))):
        first, stop, parent, _, begin, end = schedule.blocks[i]
        width = stop - first
        local_inertia = np.diag(joint_armature[first:stop])
        if step_matrix is not None:
            local_inertia += step_matrix(slice(first, stop))
        local_load = rhs[first:stop].copy()
        boundary_inertia = np.zeros((6, 6), object)
        boundary_load = np.zeros((6, rhs.shape[1]), object)
        inertia_coupling_columns = np.zeros((6, width), object)
        for node, site, child in schedule.sources[begin:end]:
            motion = columns[node]
            # Clipped cells may use only a prefix of the merged block.
            active = slice(0, motion.shape[1])
            if site >= 0:
                inertia = _spatial_inertia(*sites[site])
            else:
                inertia, force = condensed.pop(child)
                local_load[active] += motion.T @ force
                boundary_load += force
            # The boundary part of the projection is the identity. Only
            # multiply the local columns and reuse their inertia action.
            projected = inertia @ motion
            local_inertia[active, active] += motion.T @ projected
            if parent >= 0:
                boundary_inertia += inertia
                inertia_coupling_columns[:, active] += projected
        if parent < 0:
            recovery[i] = linear_algebra.record_linear_solve(local_inertia, local_load)
            continue
        solved = linear_algebra.record_linear_solve(
            local_inertia, np.column_stack((inertia_coupling_columns.T, local_load))
        )
        recovery[i] = solved
        condensed[i] = (
            boundary_inertia - inertia_coupling_columns @ solved[:, :6],
            boundary_load - inertia_coupling_columns @ solved[:, 6:],
        )
    result = np.empty_like(rhs)
    bases = []
    for i, (first, stop, parent, attach, _, _) in enumerate(schedule.blocks):
        if parent < 0:
            bases.append(np.zeros((6, rhs.shape[1]), object))
            result[first:stop] = recovery[i]
            continue
        start = schedule.blocks[parent, 0]
        motion = columns[attach]
        base = bases[parent] + motion @ result[start : start + motion.shape[1]]
        bases.append(base)
        result[first:stop] = recovery[i][:, 6:] - recovery[i][:, :6] @ base
    return result


def _world_motion(pose: np.ndarray, motion: np.ndarray) -> np.ndarray:
    """Transform a motion to world axes about the world origin.

    Args:
        pose: Parent frame pose in the world.
        motion: One or more columns of angular and linear motion in the parent frame.

    Returns:
        Spatial motion in world coordinates.
    """
    rot = pose[:3, :3]
    spin = rot @ motion[:3]
    return np.concatenate((spin, rot @ motion[3:] + cross(pose[:3, 3], spin)))


def record_recursive_dynamics(
    graph: ExpressionGraph,
    dynamics_layout: layout.DynamicsLayout,
    packed_params: np.ndarray,
    q: np.ndarray,
    v: np.ndarray,
    a: np.ndarray,
    *,
    inertia_only: bool = False,
    effort: np.ndarray | None = None,
    dt: float = 0.0,
    impedance_decomposition: CoordinateImpedanceDecomposition | None = None,
) -> np.ndarray:
    """Transport local velocities and accelerations and pull back site wrenches.

    Args:
        graph: Scalar recording for one world.
        dynamics_layout: Mass sites and parent-relative motions.
        packed_params: Packed physical parameters.
        q: Configuration in storage order.
        v: Velocity in tangent coordinates.
        a: Prescribed acceleration, zero when solving for acceleration.
        inertia_only: Omit velocity, gravity and passive loads.
        effort: Applied effort for explicit differentiation of elimination.
        dt: Implicit interval for passive forces, or zero.
        impedance_decomposition: Optional impedance between coordinate blocks.

    Returns:
        Required effort or, given applied effort, the solved acceleration.
    """
    motion_traversal = dynamics_layout.motion_traversal
    aligned_q = q[len(q) - len(v) :]
    if impedance_decomposition is not None:
        projected_load = (
            impedance_decomposition.projected_preload
            - impedance_decomposition.projected_spring_coefficients @ aligned_q
            - impedance_decomposition.impedance_factor @ v / dt
        )
        dynamics_layout = replace(
            dynamics_layout,
            coordinate_impedance=impedance_decomposition.local_coordinate_impedance,
        )
    poses, increments = eval_relative_motion(motion_traversal, packed_params, q)
    velocity = np.zeros((len(poses), 6), object)
    acceleration = np.zeros_like(velocity)
    columns = {}
    ranges = {}
    for i, row in enumerate(motion_traversal.steps[1:], 1):
        parent = int(row[traversal.PARENT])
        motion = poses[i]
        base = poses[parent]
        poses[i] = base @ motion
        velocity[i] = velocity[parent]
        acceleration[i] = acceleration[parent]
        first, stop = int(row[traversal.START]), int(row[traversal.STOP])
        if row[traversal.KIND] in (traversal.FREE, traversal.PLANAR):
            # Uniform gravity and internal loads are invariant to translation
            # and constant linear velocity. Choose an inertial frame coincident
            # with the root and matching its instantaneous translation rate.
            # Keep all acceleration columns, including linear acceleration.
            has_free_root = row[traversal.KIND] == traversal.FREE
            stop = 6 if has_free_root else 3
            poses[i][:3, 3] = base[:3, 3]
            local = (
                np.eye(6, dtype=object)
                if has_free_root
                else np.eye(6, dtype=object)[:, 2:5]
            )
            basis = _world_motion(base, local)
            columns[i] = basis
            ranges[i] = slice(0, stop)
            acceleration[i] += basis @ a[:stop]
            if not inertia_only:
                angular = 3 if has_free_root else 1
                velocity[i] += basis[:, :angular] @ v[:angular]
            continue
        if first == stop:
            continue
        sl = slice(first, stop)
        x = aligned_q[sl]
        if row[traversal.KIND] == traversal.BACKBONE:
            # Differentiate the six Magnus coordinates, then reuse the
            # same left Jacobian weights across all columns of this increment.
            xi = increments[i]
            directions = np.column_stack(
                [graph.jvp(x, xi, tangent=seed) for seed in np.eye(stop - first)]
            )
            local = left_jacobian_columns(graph, xi, directions)
        else:
            # A revolute or prismatic increment has a constant screw in
            # its parent frame. Keep the axis symbolic for parameter edits.
            offset = int(row[traversal.FIELD])
            start = 3 if row[traversal.KIND] == traversal.PRISMATIC else 0
            local = np.zeros((6, 1), object)
            local[start : start + 3, 0] = packed_params[offset : offset + 3]
        basis = _world_motion(base, local)
        columns[i] = basis
        ranges[i] = sl
        acceleration[i] += basis @ a[sl]
        if not inertia_only:
            delta = basis @ v[sl]
            velocity[i] += delta
            u = velocity[parent]
            if row[traversal.KIND] == traversal.BACKBONE:
                derivative = graph.jvp(x, local, tangent=v[sl])
                acceleration[i] += _world_motion(base, derivative @ v[sl])
            acceleration[i, :3] += cross(u[:3], delta[:3])
            acceleration[i, 3:] += cross(u[:3], delta[3:]) + cross(u[3:], delta[:3])
    # During mixed differentiation a is the fixed primal solution. During
    # elimination a is zero and the unknown response goes into each pivot.
    passive_velocity = v
    if dt:
        passive_velocity = v + dt * a
        aligned_q = aligned_q + dt * passive_velocity
    joint_armature, passive_force, *_ = eval_armature_and_passive_terms(
        dynamics_layout, packed_params, aligned_q, passive_velocity
    )
    wrench = np.zeros_like(velocity)
    sites = []
    for node, site in zip(
        motion_traversal.targets, dynamics_layout.mass_sites, strict=True
    ):
        pose, m, tensor = eval_mass_site(
            motion_traversal,
            packed_params,
            aligned_q,
            node,
            poses[node],
            site,
            passive_force,
        )
        r = pose[:3, 3]
        inertia = pose[:3, :3] @ tensor @ pose[:3, :3].T
        if effort is not None:
            sites.append((r, m, inertia))
        omega = velocity[node, :3]
        alpha = acceleration[node, :3]
        linear = acceleration[node, 3:] + cross(alpha, r)
        if not inertia_only:
            linear += (
                cross(omega, velocity[node, 3:] + cross(omega, r)) - packed_params[:3]
            )
        force = linear * m
        moment = inertia @ alpha + cross(omega, inertia @ omega) + cross(r, force)
        wrench[node] += np.r_[moment, force]
    loads = joint_armature * a
    if not inertia_only:
        loads += passive_force
    for i in reversed(range(1, len(poses))):
        if i in columns:
            loads[ranges[i]] += columns[i].T @ wrench[i]
        wrench[int(motion_traversal.steps[i, traversal.PARENT])] += wrench[i]
    if effort is None:
        return loads

    def step_matrix(block: slice) -> np.ndarray:
        """Record one passive contribution to the effective inertia.

        Args:
            block: Local velocity range.

        Returns:
            Implicit correction restricted to this block.
        """
        return eval_effective_inertia_correction(
            graph, v[block], passive_force[block], dt
        )

    rhs = (effort - loads)[:, None]
    if impedance_decomposition is not None:
        rhs = np.column_stack((rhs, impedance_decomposition.impedance_factor.T))
    solved = record_block_elimination(
        motion_traversal,
        columns,
        sites,
        joint_armature,
        rhs,
        step_matrix if dt else None,
    )
    uncoupled_acceleration = solved[:, 0]
    if impedance_decomposition is None:
        return uncoupled_acceleration
    impedance_response = solved[:, 1:]
    return (
        uncoupled_acceleration
        + impedance_response
        @ linear_algebra.record_linear_solve(
            np.eye(len(projected_load))
            + impedance_decomposition.impedance_factor @ impedance_response,
            projected_load
            - impedance_decomposition.impedance_factor @ uncoupled_acceleration,
        )
    )
