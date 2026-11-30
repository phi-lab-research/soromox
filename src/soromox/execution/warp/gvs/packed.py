"""Native per-world descriptors for mixed fixed and floating GVS chains.

Each descriptor references caller-owned array views for one world. Work maps contain
``(world_index, local_index, 0)`` triples; arrays remain alive in the caller.
"""

import warp as wp

from .chain import persistent_chain_at
from .floating_chain import floating_persistent_chain_at


@wp.struct
class GVSMixedChainData:
    """GVS chain buffers for a world with either a fixed or floating base.

    Array fields are non-owning views; the caller must retain their allocations
    for every launch and captured graph. Batched fields use one environment
    (``E = 1``); structural fields use this world's own dimensions.

    Each world supplies its complete generalized velocity in ``qd``. Fixed
    worlds use ``gravity_base``; floating worlds use ``base_pose`` and
    ``gravity_world``. Fields for the other base type may be empty.

    Attributes:
        base_pose: Runtime scalar-last quaternion poses with shape ``(E, 7)``.
        qd: Generalized velocities, including six base entries for floating worlds.
        global_to_local: Internal active-to-local link-coordinate map.
        active_dofs: Cumulative internal coordinate count by segment.
        weighted_masses: Weighted spatial inertias with shape ``(S * P, 6)``
            for diagonals or ``(S * P, 36)`` for row-major full matrices.
            P includes the unit-weight link-tip slot when present.
        gravity_base: Base-frame gravity.
        gravity_world: World-frame spatial gravity.
        joint_adjoint: Flattened joint inverse adjoints.
        joint_adjoint_dot: Flattened joint-adjoint derivatives.
        joint_tangent: Internal joint tangents.
        joint_tangent_dot_qd: Joint tangent-derivative actions.
        joint_velocity: Internal joint spatial velocities.
        cell_adjoint: Flattened cell inverse adjoints.
        cell_tangent_local: Cell tangents in padded local coordinates.
        cell_link_velocity: Internal link velocities per cell.
        cell_step_velocity: Internal Magnus-step velocities per cell.
        cell_tangent_velocity_dot: Cell tangent-derivative actions.
        num_cells_array: One-entry array containing cells per segment.
        lanes_per_block: One-entry array containing cooperative lanes.
        mass_wrenches: Node mass-wrench columns, shaped by ``chain_outputs()``.
        velocity_wrenches: Node convective-wrench history.
        gravity_wrenches: Node gravity-wrench history.
        inertia: Batched inertia output; includes six base velocities for floating worlds.
        coriolis_qd: Batched convective-force output matching the velocity dimension.
        gravity_force: Batched gravity-force output matching the velocity dimension.
    """

    joint_adjoint: wp.array2d[wp.float64]
    joint_adjoint_dot: wp.array2d[wp.float64]
    joint_tangent: wp.array2d[wp.float64]
    joint_tangent_dot_qd: wp.array2d[wp.float64]
    joint_velocity: wp.array2d[wp.float64]
    cell_adjoint: wp.array2d[wp.float64]
    cell_tangent_local: wp.array2d[wp.float64]
    cell_link_velocity: wp.array2d[wp.float64]
    cell_step_velocity: wp.array2d[wp.float64]
    cell_tangent_velocity_dot: wp.array2d[wp.float64]
    global_to_local: wp.array2d[wp.int32]
    active_dofs: wp.array[wp.int32]
    qd: wp.array2d[wp.float64]
    weighted_masses: wp.array2d[wp.float64]
    gravity_base: wp.array[wp.float64]
    num_cells_array: wp.array[wp.int32]
    lanes_per_block: wp.array[wp.int32]
    mass_wrenches: wp.array2d[wp.float64]
    velocity_wrenches: wp.array2d[wp.float64]
    gravity_wrenches: wp.array2d[wp.float64]
    inertia: wp.array3d[wp.float64]
    coriolis_qd: wp.array2d[wp.float64]
    gravity_force: wp.array2d[wp.float64]
    base_pose: wp.array2d[wp.float64]
    gravity_world: wp.array[wp.float64]


@wp.kernel(enable_backward=False)
def packed_mixed_chain_kernel(
    world_data: wp.array[GVSMixedChainData],
    work_items: wp.array[wp.vec3i],
    is_floating: wp.array[wp.int32],
):
    """Evaluate mixed fixed-base and floating-base GVS chain dynamics using packed world data.

    Each selected descriptor contains one world (E = 1). Structure and numerical
    model parameters may differ between worlds. Descriptors may share allocations
    when their values match.

    Launch with ``wp.launch_tiled(..., dim=len(work_items), block_dim=B)``.
    Each block cooperates on one work item; all lanes must participate.
    Use the same block size as the arrays' ``lanes_per_block[0]``.

    Args:
        world_data: Device array of per-world data views, including caller-owned
            outputs and workspaces. Keep every referenced allocation alive.
        work_items: INT32 triples ``(world_index, local_index, 0)``. The local
            index is zero (one work item per world). The third component is zero.
        is_floating: One INT32 flag per world; zero selects the fixed-base
            recurrence and one selects the floating-base recurrence.

    Returns:
        None. Updates the selected worlds' output arrays and workspaces in place.
    """
    item, lane = wp.tid()
    world = work_items[item][0]
    data = world_data[world]
    if is_floating[world] == 0:
        persistent_chain_at(
            0,
            lane,
            data.qd,
            data.global_to_local,
            data.active_dofs,
            data.weighted_masses,
            data.gravity_base,
            data.joint_adjoint,
            data.joint_adjoint_dot,
            data.joint_tangent,
            data.joint_tangent_dot_qd,
            data.joint_velocity,
            data.cell_adjoint,
            data.cell_tangent_local,
            data.cell_link_velocity,
            data.cell_step_velocity,
            data.cell_tangent_velocity_dot,
            data.num_cells_array,
            data.lanes_per_block,
            data.mass_wrenches,
            data.velocity_wrenches,
            data.gravity_wrenches,
            data.inertia,
            data.coriolis_qd,
            data.gravity_force,
        )
    else:
        floating_persistent_chain_at(
            0,
            lane,
            data.base_pose,
            data.qd,
            data.global_to_local,
            data.active_dofs,
            data.weighted_masses,
            data.gravity_world,
            data.joint_adjoint,
            data.joint_adjoint_dot,
            data.joint_tangent,
            data.joint_tangent_dot_qd,
            data.joint_velocity,
            data.cell_adjoint,
            data.cell_tangent_local,
            data.cell_link_velocity,
            data.cell_step_velocity,
            data.cell_tangent_velocity_dot,
            data.num_cells_array,
            data.lanes_per_block,
            data.mass_wrenches,
            data.velocity_wrenches,
            data.gravity_wrenches,
            data.inertia,
            data.coriolis_qd,
            data.gravity_force,
        )
