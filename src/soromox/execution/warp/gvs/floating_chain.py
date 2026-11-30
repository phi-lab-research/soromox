# ruff: noqa: I001, UP018
"""Floating-base persistent whole-chain GVS dynamics kernel."""

from __future__ import annotations

from functools import cache

import warp as wp

from soromox.execution.warp.gvs._dynamics import (
    make_projection_kernel,
    make_chain_sweep,
    validate_history_shapes,
)

wp.set_module_options({"enable_backward": False})

SPATIAL_DIM = 6


def _make_floating_persistent_chain_at(
    diagonal: bool,
    homogeneous: bool = False,
    defer_projection: bool = False,
) -> wp.Function:
    """Bind the shared spatial sweep to this chain's root convention.

    Args:
        diagonal: Whether weighted inertias always use diagonal storage.
        homogeneous: Whether all worlds share a common batched array layout.
        defer_projection: Whether to leave composite wrench histories for a
            separate projection kernel.

    Returns:
        Warp function with the native chain argument and workspace layout.
    """
    sweep = make_chain_sweep(diagonal, True, homogeneous, defer_projection)

    @wp.func
    def floating_persistent_chain_at(
        environment: int,
        lane: int,
        base_pose: wp.array2d[wp.float64],
        qd: wp.array2d[wp.float64],
        global_to_local: wp.array2d[wp.int32],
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
        num_cells_array: wp.array[wp.int32],
        lanes_per_block: wp.array[wp.int32],
        mass_wrenches: wp.array2d[wp.float64],
        velocity_wrenches: wp.array2d[wp.float64],
        gravity_wrenches: wp.array2d[wp.float64],
        inertia: wp.array3d[wp.float64],
        coriolis_qd: wp.array2d[wp.float64],
        gravity_force: wp.array2d[wp.float64],
    ):
        """Execute the shared spatial sweep using the native chain arguments.

        Args:
            environment: World index within the batched arrays.
            lane: Cooperative lane index assigned to this sweep.
            base_pose: Root poses in ``[qx, qy, qz, qw, x, y, z]`` order.
            qd: Generalized velocities including the six root velocities.
            global_to_local: Active-to-local link-coordinate map; negative entries identify
                joints.
            active_dofs: Cumulative internal velocity count after each segment.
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
            num_cells_array: One-entry array containing the number of cells per segment.
            lanes_per_block: One-entry array containing the cooperative lane count.
            mass_wrenches: Node mass-wrench columns, shaped by ``chain_outputs()``.
            velocity_wrenches: Node convective-wrench history.
            gravity_wrenches: Node gravity-wrench history.
            inertia: Writable mass matrices, shape ``(worlds, num_velocities,
                num_velocities)``.
            coriolis_qd: Writable convective forces, shape ``(worlds, num_velocities)``.
            gravity_force: Writable gravity forces, shape ``(worlds, num_velocities)``.

        Returns:
            None. Writes wrench histories and, unless projection is deferred,
            the mass matrix, convective force and gravity force. Deferred mode
            leaves composite wrenches for the projection kernel.
        """
        sweep(
            environment,
            lane,
            True,
            base_pose,
            qd,
            global_to_local,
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
            num_cells_array,
            lanes_per_block,
            mass_wrenches,
            velocity_wrenches,
            gravity_wrenches,
            inertia,
            coriolis_qd,
            gravity_force,
        )

    return floating_persistent_chain_at


floating_persistent_chain_at = _make_floating_persistent_chain_at(False)
_diagonal_floating_persistent_chain_at = _make_floating_persistent_chain_at(
    True, homogeneous=True
)


@wp.struct
class GVSFloatingChainData:
    """Floating-base GVS chain inputs, propagation workspaces and dynamics outputs.

    Array fields are non-owning views; the caller must retain their allocations
    for every launch and captured graph. Homogeneous kernels receive this struct
    directly with batched fields spanning E worlds and shared structural fields.
    Packed kernels select it from a device array with E = 1 per descriptor; each
    descriptor may have its own structural dimensions and parameter values.

    Attributes:
        base_pose: Runtime scalar-last quaternion poses with shape ``(E, 7)``.
        qd: Total angular-first generalized velocities.
        global_to_local: Internal active-to-local link-coordinate map.
        active_dofs: Cumulative internal coordinate count by segment.
        weighted_masses: Weighted spatial inertias with shape ``(S * P, 6)``
            for diagonals or ``(S * P, 36)`` for row-major full matrices.
            P includes the unit-weight link-tip slot when present.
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
        inertia: Batched augmented inertia output.
        coriolis_qd: Batched augmented convective-force output.
        gravity_force: Batched augmented generalized-gravity output.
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
    base_pose: wp.array2d[wp.float64]
    qd: wp.array2d[wp.float64]
    weighted_masses: wp.array2d[wp.float64]
    gravity_world: wp.array[wp.float64]
    num_cells_array: wp.array[wp.int32]
    lanes_per_block: wp.array[wp.int32]
    mass_wrenches: wp.array2d[wp.float64]
    velocity_wrenches: wp.array2d[wp.float64]
    gravity_wrenches: wp.array2d[wp.float64]
    inertia: wp.array3d[wp.float64]
    coriolis_qd: wp.array2d[wp.float64]
    gravity_force: wp.array2d[wp.float64]


def _make_homogeneous_floating_persistent_chain_kernel(
    chain_at: wp.Function,
    block_dim: int | None = None,
) -> wp.Kernel:
    """Create a homogeneous entry kernel for one inertia implementation.

    Args:
        chain_at: Floating-base Warp chain function with the shared traversal
            signature and the desired inertia implementation.
        block_dim: Optional CUDA launch bound. Match the requested sweep block
            size so compilation reserves sufficient registers per block.

    Returns:
        A Warp kernel accepting ``GVSFloatingChainData``, registered in its own
        module and executing the supplied chain function once per environment.
    """

    @wp.kernel(enable_backward=False, module="unique", launch_bounds=block_dim)
    def homogeneous_floating_persistent_chain_kernel(data: GVSFloatingChainData):
        """Assemble dynamics for a homogeneous batch of floating-base chains.

        All worlds use the same structural dimensions and coordinate layout. Dimensions:
        E = worlds, B = threads per block.

        Shared across worlds: ``global_to_local``, ``active_dofs``,
        ``weighted_masses``,
        ``gravity_world``, ``num_cells_array``,         ``lanes_per_block``.

        State, computed operator, workspace and output arrays carry the world axis,
        either explicitly or flattened as documented by the struct. Values may differ by
        world.

        Launch with ``wp.launch_tiled(..., dim=E, block_dim=B)``. Set
        ``lanes_per_block[0] = B``; each block handles one world.

        Joint and cell Lie operators are shared with the fixed pipeline. The
        floating entry specializes root initialization, shifted internal columns,
        augmented causal widths, and full dynamics accumulation.

        Args:
            data: Shared GVSFloatingChainData layout referencing the complete homogeneous
                batch (E worlds). See the struct for field shapes and ownership.

        Returns:
            None. Workspaces and outputs are updated in place.
        """
        environment, lane = wp.tid()
        chain_at(
            environment,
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

    return homogeneous_floating_persistent_chain_kernel


homogeneous_floating_persistent_chain_kernel = (
    _make_homogeneous_floating_persistent_chain_kernel(
        _make_floating_persistent_chain_at(False, homogeneous=True)
    )
)
_diagonal_homogeneous_floating_persistent_chain_kernel = (
    _make_homogeneous_floating_persistent_chain_kernel(
        _diagonal_floating_persistent_chain_at
    )
)


_project_floating_persistent_chain_kernel = make_projection_kernel(
    GVSFloatingChainData, floating=True
)


@wp.kernel(enable_backward=False)
def packed_floating_persistent_chain_kernel(
    world_data: wp.array[GVSFloatingChainData],
    work_items: wp.array[wp.vec3i],
):
    """Traverse one augmented floating GVS chain per cooperative block using packed world data.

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

    Returns:
        None. Workspaces and outputs are updated in place.
    """
    item, lane = wp.tid()
    entry = work_items[item]
    data = world_data[entry[0]]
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


@cache
def _deferred_kernel(diagonal: bool, block_dim: int) -> wp.Kernel:
    """Compile the floating-root sweep with a matching CUDA launch bound.

    Args:
        diagonal: Whether weighted inertias use diagonal storage.
        block_dim: Requested CUDA threads per block, used as the launch bound.

    Returns:
        Cached homogeneous sweep kernel that writes composite-wrench histories
        for a subsequent projection launch.
    """
    return _make_homogeneous_floating_persistent_chain_kernel(
        _make_floating_persistent_chain_at(
            diagonal, homogeneous=True, defer_projection=True
        ),
        block_dim=block_dim,
    )


def launch_homogeneous_floating_persistent_chain(
    base_pose: wp.array2d[wp.float64],
    qd: wp.array2d[wp.float64],
    global_to_local: wp.array2d[wp.int32],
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
    num_cells: wp.array[wp.int32],
    lanes_per_block: wp.array[wp.int32],
    block_dim: int,
    mass_wrenches: wp.array2d[wp.float64],
    velocity_wrenches: wp.array2d[wp.float64],
    gravity_wrenches: wp.array2d[wp.float64],
    inertia: wp.array3d[wp.float64],
    coriolis_qd: wp.array2d[wp.float64],
    gravity_force: wp.array2d[wp.float64],
):
    """Launch floating persistent chain for a homogeneous batch.

    All worlds use the same structural dimensions and coordinate layout.

    Shared across worlds: ``global_to_local``, ``active_dofs``,
    ``weighted_masses``,
    ``gravity_world``, ``num_cells``, ``lanes_per_block``,
    ``block_dim``.

    State, computed operator, workspace and output arrays carry the world axis,
    either explicitly or flattened as documented in Args. Their values may differ by
    world.

    The launcher derives its work grid from these common dimensions and enqueues the
    homogeneous kernels on the current Warp stream.

    Args:
        base_pose: Batched runtime scalar-last quaternion poses.
        qd: Batched total generalized velocities.
        global_to_local: Internal active-to-local link-coordinate map.
        active_dofs: Cumulative internal coordinate count by segment.
        weighted_masses: Weighted spatial inertias with shape ``(S * P, 6)``
            for diagonals or ``(S * P, 36)`` for row-major full matrices.
            P includes the unit-weight link-tip slot when present.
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
        num_cells: One-entry array containing cells per segment.
        lanes_per_block: One-entry array containing cooperative lanes.
        block_dim: CUDA threads per persistent block, or one on CPU.
        mass_wrenches: Node mass-wrench columns, shaped by ``chain_outputs()``.
        velocity_wrenches: Node convective-wrench history.
        gravity_wrenches: Node gravity-wrench history.
        inertia: Batched augmented inertia output.
        coriolis_qd: Batched augmented convective-force output.
        gravity_force: Batched augmented generalized-gravity output.

    Returns:
        None. Workspaces and outputs are updated in place.
    """
    validate_history_shapes(
        joint_adjoint,
        cell_adjoint,
        qd,
        mass_wrenches,
        velocity_wrenches,
        gravity_wrenches,
    )
    data = GVSFloatingChainData()
    data.joint_adjoint = joint_adjoint
    data.joint_adjoint_dot = joint_adjoint_dot
    data.joint_tangent = joint_tangent
    data.joint_tangent_dot_qd = joint_tangent_dot_qd
    data.joint_velocity = joint_velocity
    data.cell_adjoint = cell_adjoint
    data.cell_tangent_local = cell_tangent_local
    data.cell_link_velocity = cell_link_velocity
    data.cell_step_velocity = cell_step_velocity
    data.cell_tangent_velocity_dot = cell_tangent_velocity_dot
    data.global_to_local = global_to_local
    data.active_dofs = active_dofs
    data.base_pose = base_pose
    data.qd = qd
    data.weighted_masses = weighted_masses
    data.gravity_world = gravity_world
    data.num_cells_array = num_cells
    data.lanes_per_block = lanes_per_block
    data.mass_wrenches = mass_wrenches
    data.velocity_wrenches = velocity_wrenches
    data.gravity_wrenches = gravity_wrenches
    data.inertia = inertia
    data.coriolis_qd = coriolis_qd
    data.gravity_force = gravity_force
    if qd.device.is_cuda:
        kernel = _deferred_kernel(weighted_masses.shape[1] == SPATIAL_DIM, block_dim)
        wp.launch_tiled(kernel, dim=qd.shape[0], inputs=[data], block_dim=block_dim)
        wp.launch(
            _project_floating_persistent_chain_kernel,
            dim=(
                qd.shape[0],
                qd.shape[1] * (qd.shape[1] + 1) // 2 + 2 * qd.shape[1],
            ),
            inputs=[data],
            block_dim=128,
        )
    else:
        kernel = (
            _diagonal_homogeneous_floating_persistent_chain_kernel
            if weighted_masses.shape[1] == SPATIAL_DIM
            else homogeneous_floating_persistent_chain_kernel
        )
        wp.launch_tiled(kernel, dim=qd.shape[0], inputs=[data], block_dim=block_dim)


scalable_floating_persistent_chain = wp.jax_callable(
    launch_homogeneous_floating_persistent_chain, num_outputs=6
)

__all__ = [
    "homogeneous_floating_persistent_chain_kernel",
    "launch_homogeneous_floating_persistent_chain",
]


__all__ += ["GVSFloatingChainData", "packed_floating_persistent_chain_kernel"]
