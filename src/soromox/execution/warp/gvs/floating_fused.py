# ruff: noqa: I001, UP018
"""GVS dynamics and threadlike actuator-force launches."""

from __future__ import annotations

import warp as wp

from soromox.execution.warp.gvs.actuation.threadlike import (
    launch_homogeneous_gvs_threadlike_actuation_force,
)
from soromox.execution.warp.common.floating_base import launch_prepend_zeros
from soromox.execution.warp.gvs.floating_chain import (
    launch_homogeneous_floating_persistent_chain,
)

wp.set_module_options({"enable_backward": False})


def launch_gvs_floating_dynamics_and_threadlike_actuation_force(
    base_pose: wp.array2d[wp.float64],
    q_internal: wp.array2d[wp.float64],
    qd: wp.array2d[wp.float64],
    controls: wp.array2d[wp.float64],
    link_global_to_local: wp.array2d[wp.int32],
    active_dofs: wp.array[wp.int32],
    weighted_masses: wp.array2d[wp.float64],
    gravity_world: wp.array[wp.float64],
    joint_adjoint: wp.array2d[wp.float64],
    joint_adjoint_dot: wp.array2d[wp.float64],
    joint_tangent: wp.array2d[wp.float64],
    joint_tangent_dot_qd: wp.array2d[wp.float64],
    joint_velocity: wp.array2d[wp.float64],
    cell_adjoint: wp.array2d[wp.float64],
    cell_tangent_local: wp.array2d[wp.float64],
    cell_link_velocity: wp.array2d[wp.float64],
    cell_step_velocity: wp.array2d[wp.float64],
    cell_tangent_velocity_dot: wp.array2d[wp.float64],
    link_local_to_global: wp.array2d[wp.int32],
    link_basis: wp.array4d[wp.float64],
    reference_strain: wp.array3d[wp.float64],
    physical_points: wp.array2d[wp.float64],
    integration_weights: wp.array2d[wp.float64],
    routing_intercepts: wp.array2d[wp.float64],
    routing_slopes: wp.array2d[wp.float64],
    path_start_segments: wp.array[wp.int32],
    path_end_segments: wp.array[wp.int32],
    coordinate_scales: wp.array[wp.float64],
    epsilons: wp.array[wp.float64],
    num_cells: wp.array[wp.int32],
    lanes_per_block: wp.array[wp.int32],
    block_dim: int,
    mass_wrenches: wp.array2d[wp.float64],
    velocity_wrenches: wp.array2d[wp.float64],
    gravity_wrenches: wp.array2d[wp.float64],
    inertia: wp.array3d[wp.float64],
    coriolis_qd: wp.array2d[wp.float64],
    gravity_force: wp.array2d[wp.float64],
    strain_workspace: wp.array4d[wp.float64],
    actuation_internal: wp.array2d[wp.float64],
    actuation_force: wp.array2d[wp.float64],
):
    """Assemble dynamics and threadlike actuator efforts for a homogeneous batch.

    All worlds share structure and physical parameters. The caller owns every
    workspace and output; the launch sequence supports CUDA graph capture.

    Args:
        base_pose: Root poses, shape ``(E, 7)``, in ``[qx, qy, qz, qw, x, y, z]`` order.
        q_internal: Internal configurations, shape ``(E, D_internal)``.
        qd: Generalized velocities, shape ``(E, D)``; floating worlds include six base
            entries.
        controls: Batched direct-effort controls ``(E, A)``.
        link_global_to_local: Per-segment map from active internal to local link
            coordinates.
        active_dofs: Cumulative internal qd count after each segment.
        weighted_masses: Weighted spatial inertias, with 6 diagonal or 36 row-major
            entries per item.
        gravity_world: Six-component gravity expressed in the world frame.
        joint_adjoint: Stacked joint inverse adjoints, six rows per joint and world.
        joint_adjoint_dot: Time derivatives of the stacked joint inverse adjoints.
        joint_tangent: Joint tangent columns in active internal coordinates.
        joint_tangent_dot_qd: Joint tangent-derivative actions, six rows per joint.
        joint_velocity: Joint relative spatial velocities, six rows per joint.
        cell_adjoint: Stacked cell inverse adjoints, six rows per cell and world.
        cell_tangent_local: Cell tangent columns in padded local coordinates.
        cell_link_velocity: Cell tangent actions on local link velocities.
        cell_step_velocity: Relative body velocities of the Magnus steps.
        cell_tangent_velocity_dot: Cell tangent-derivative actions on link velocities.
        link_local_to_global: Padded link-local to active-coordinate map.
        link_basis: Length-scaled link basis ``(S, Q, 6, L)``.
        reference_strain: Reference strain ``(S, Q, 6)``.
        physical_points: Global backbone coordinates ``(S, Q)``.
        integration_weights: Physical quadrature weights ``(S, Q)``.
        routing_intercepts: Linear-routing intercept vectors ``(A, 3)``.
        routing_slopes: Linear-routing slope vectors ``(A, 3)``.
        path_start_segments: Inclusive first segment for every path.
        path_end_segments: Inclusive last segment for every path.
        coordinate_scales: Signed or physical scale for every path.
        epsilons: One-entry array containing the normalization threshold.
        num_cells: One-entry array containing cells per segment.
        lanes_per_block: One-entry array containing the cooperative lane count.
        block_dim: CUDA threads per persistent block, or one on CPU.
        mass_wrenches: Node mass-wrench columns, shaped by ``chain_outputs()``.
        velocity_wrenches: Node convective-wrench history.
        gravity_wrenches: Node gravity-wrench history.
        inertia: Writable mass matrices, shape ``(worlds, num_velocities,
            num_velocities)``.
        coriolis_qd: Writable convective forces, shape ``(worlds, num_velocities)``.
        gravity_force: Writable gravity forces, shape ``(worlds, num_velocities)``.
        strain_workspace: Caller-owned workspace ``(E, S, Q, 6)``.
        actuation_internal: Writable internal actuator efforts, shape ``(E,
            D_internal)``.
        actuation_force: Writable generalized actuator efforts, shape ``(E, D)``.

    Returns:
        None. Updates the dynamics and actuator-force outputs in place.
    """
    launch_homogeneous_floating_persistent_chain(
        base_pose,
        qd,
        link_global_to_local,
        active_dofs,
        weighted_masses,
        gravity_world,
        joint_adjoint,
        joint_adjoint_dot,
        joint_tangent,
        joint_tangent_dot_qd,
        joint_velocity,
        cell_adjoint,
        cell_tangent_local,
        cell_link_velocity,
        cell_step_velocity,
        cell_tangent_velocity_dot,
        num_cells,
        lanes_per_block,
        block_dim,
        mass_wrenches,
        velocity_wrenches,
        gravity_wrenches,
        inertia,
        coriolis_qd,
        gravity_force,
    )
    launch_homogeneous_gvs_threadlike_actuation_force(
        q_internal,
        controls,
        link_local_to_global,
        link_global_to_local,
        link_basis,
        reference_strain,
        physical_points,
        integration_weights,
        routing_intercepts,
        routing_slopes,
        path_start_segments,
        path_end_segments,
        coordinate_scales,
        epsilons,
        strain_workspace,
        actuation_internal,
    )
    launch_prepend_zeros(actuation_internal, 6, actuation_force)


gvs_floating_dynamics_and_threadlike_actuation_force = wp.jax_callable(
    launch_gvs_floating_dynamics_and_threadlike_actuation_force,
    num_outputs=9,
)

__all__ = ["launch_gvs_floating_dynamics_and_threadlike_actuation_force"]
