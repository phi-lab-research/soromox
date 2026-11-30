# ruff: noqa: I001, UP018
"""Floating-base persistent whole-chain GVS dynamics kernel.

The augmented root and accumulator kernel remains separate from
:mod:`gvs.chain` to preserve the fixed module's generated source, cache key,
and compile graph. Local joint/cell operators and spatial primitives are shared
below this entry-kernel boundary.
"""

from __future__ import annotations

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
        global_to_local: wp.array2d[wp.int32],
        active_dofs: wp.array[wp.int32],
        base_pose: wp.array2d[wp.float64],
        velocity: wp.array2d[wp.float64],
        inertia_upper_rows: wp.array[wp.int32],
        inertia_upper_columns: wp.array[wp.int32],
        weighted_masses: wp.array2d[wp.float64],
        gravity_world: wp.array[wp.float64],
        num_cells_array: wp.array[wp.int32],
        num_quadrature_array: wp.array[wp.int32],
        lanes_per_block: wp.array[wp.int32],
        jacobian_first: wp.array2d[wp.float64],
        jacobian_dot_qd_first: wp.array2d[wp.float64],
        velocity_first: wp.array2d[wp.float64],
        gravity_first: wp.array2d[wp.float64],
        jacobian_second: wp.array2d[wp.float64],
        jacobian_dot_qd_second: wp.array2d[wp.float64],
        velocity_second: wp.array2d[wp.float64],
        gravity_second: wp.array2d[wp.float64],
        inertia: wp.array3d[wp.float64],
        coriolis_qd: wp.array2d[wp.float64],
        gravity_force: wp.array2d[wp.float64],
    ):
        """Execute the shared spatial sweep using the native chain arguments.

        Args:
            environment: World index within the batched arrays.
            lane: Cooperative lane index assigned to this sweep.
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
            global_to_local: Active-to-local link-coordinate map; negative entries identify
                joints.
            active_dofs: Cumulative internal velocity count after each segment.
            base_pose: Root poses as position followed by scalar-first quaternion.
            velocity: Generalized velocities including the six root velocities.
            inertia_upper_rows: Unused by this assembly; supplied for native call
                compatibility.
            inertia_upper_columns: Unused by this assembly; supplied for native call
                compatibility.
            weighted_masses: Weighted spatial inertias, with 6 diagonal or 36 row-major
                entries per item.
            gravity_world: Six-component gravity expressed in the world frame.
            num_cells_array: One-entry array containing the number of cells per segment.
            num_quadrature_array: Unused by this assembly; supplied for native call
                compatibility.
            lanes_per_block: One-entry array containing the cooperative lane count.
            jacobian_first: Writable node mass-wrench history, allocated by
                ``chain_outputs()``.
            jacobian_dot_qd_first: Writable node convective-wrench history.
            velocity_first: Unused by this assembly; supplied for native call compatibility.
            gravity_first: Writable node gravity-wrench history.
            jacobian_second: Unused by this assembly; supplied for native call
                compatibility.
            jacobian_dot_qd_second: Unused by this assembly; supplied for native call
                compatibility.
            velocity_second: Unused by this assembly; supplied for native call
                compatibility.
            gravity_second: Unused by this assembly; supplied for native call compatibility.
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
            global_to_local,
            active_dofs,
            base_pose,
            velocity,
            weighted_masses,
            gravity_world,
            num_cells_array,
            lanes_per_block,
            jacobian_first,
            jacobian_dot_qd_first,
            velocity_first,
            gravity_first,
            jacobian_second,
            jacobian_dot_qd_second,
            velocity_second,
            gravity_second,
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
        global_to_local: Internal active-to-local link-coordinate map.
        active_dofs: Cumulative internal coordinate count by segment.
        base_pose: Runtime scalar-last quaternion poses with shape ``(E, 7)``.
        velocity: Total angular-first generalized velocities.
        inertia_upper_rows: Packed augmented upper-inertia row indices.
        inertia_upper_columns: Packed augmented upper-inertia column indices.
        weighted_masses: Weighted spatial inertias with shape ``(S * P, 6)``
            for diagonals or ``(S * P, 36)`` for row-major full matrices.
            P includes the unit-weight link-tip slot when present.
        gravity_world: World-frame spatial gravity.
        num_cells_array: One-entry array containing cells per segment.
        num_quadrature_array: One-entry array containing quadrature count.
        lanes_per_block: One-entry array containing cooperative lanes.
        jacobian_first: Node mass-wrench scratch, sized by ``chain_outputs()``.
        jacobian_dot_qd_first: Node velocity-wrench scratch.
        velocity_first: Unused by this assembly; supplied for native call compatibility.
        gravity_first: Node gravity-wrench scratch.
        jacobian_second: Unused by this assembly; supplied for native call compatibility.
        jacobian_dot_qd_second: Unused by this assembly; supplied for native call compatibility.
        velocity_second: Unused by this assembly; supplied for native call compatibility.
        gravity_second: Unused by this assembly; supplied for native call compatibility.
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
    velocity: wp.array2d[wp.float64]
    inertia_upper_rows: wp.array[wp.int32]
    inertia_upper_columns: wp.array[wp.int32]
    weighted_masses: wp.array2d[wp.float64]
    gravity_world: wp.array[wp.float64]
    num_cells_array: wp.array[wp.int32]
    num_quadrature_array: wp.array[wp.int32]
    lanes_per_block: wp.array[wp.int32]
    jacobian_first: wp.array2d[wp.float64]
    jacobian_dot_qd_first: wp.array2d[wp.float64]
    velocity_first: wp.array2d[wp.float64]
    gravity_first: wp.array2d[wp.float64]
    jacobian_second: wp.array2d[wp.float64]
    jacobian_dot_qd_second: wp.array2d[wp.float64]
    velocity_second: wp.array2d[wp.float64]
    gravity_second: wp.array2d[wp.float64]
    inertia: wp.array3d[wp.float64]
    coriolis_qd: wp.array2d[wp.float64]
    gravity_force: wp.array2d[wp.float64]


def _make_homogeneous_floating_persistent_chain_kernel(
    chain_at: wp.Function,
) -> wp.Kernel:
    """Create a homogeneous entry kernel for one inertia implementation.

    Args:
        chain_at: Floating-base Warp chain function with the shared traversal
            signature and the desired inertia implementation.

    Returns:
        A Warp kernel accepting ``GVSFloatingChainData``, registered in its own
        module and executing the supplied chain function once per environment.
    """

    @wp.kernel(enable_backward=False, module="unique")
    def homogeneous_floating_persistent_chain_kernel(data: GVSFloatingChainData):
        """Assemble dynamics for a homogeneous batch of floating-base chains.

        All worlds use the same structural dimensions and coordinate layout. Dimensions:
        E = worlds, B = threads per block.

        Shared across worlds: ``global_to_local``, ``active_dofs``,
        ``inertia_upper_rows``, ``inertia_upper_columns``, ``weighted_masses``,
        ``gravity_world``, ``num_cells_array``, ``num_quadrature_array``,
        ``lanes_per_block``.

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
            data.global_to_local,
            data.active_dofs,
            data.base_pose,
            data.velocity,
            data.inertia_upper_rows,
            data.inertia_upper_columns,
            data.weighted_masses,
            data.gravity_world,
            data.num_cells_array,
            data.num_quadrature_array,
            data.lanes_per_block,
            data.jacobian_first,
            data.jacobian_dot_qd_first,
            data.velocity_first,
            data.gravity_first,
            data.jacobian_second,
            data.jacobian_dot_qd_second,
            data.velocity_second,
            data.gravity_second,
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


_deferred_floating_persistent_chain_kernel = (
    _make_homogeneous_floating_persistent_chain_kernel(
        _make_floating_persistent_chain_at(
            False, homogeneous=True, defer_projection=True
        )
    )
)
_diagonal_deferred_floating_persistent_chain_kernel = (
    _make_homogeneous_floating_persistent_chain_kernel(
        _make_floating_persistent_chain_at(
            True, homogeneous=True, defer_projection=True
        )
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
            index is zero (one work item per world). The third component is reserved.

    Returns:
        None. Workspaces and outputs are updated in place.
    """
    item, lane = wp.tid()
    entry = work_items[item]
    data = world_data[entry[0]]
    floating_persistent_chain_at(
        0,
        lane,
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
        data.global_to_local,
        data.active_dofs,
        data.base_pose,
        data.velocity,
        data.inertia_upper_rows,
        data.inertia_upper_columns,
        data.weighted_masses,
        data.gravity_world,
        data.num_cells_array,
        data.num_quadrature_array,
        data.lanes_per_block,
        data.jacobian_first,
        data.jacobian_dot_qd_first,
        data.velocity_first,
        data.gravity_first,
        data.jacobian_second,
        data.jacobian_dot_qd_second,
        data.velocity_second,
        data.gravity_second,
        data.inertia,
        data.coriolis_qd,
        data.gravity_force,
    )


def launch_homogeneous_floating_persistent_chain(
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
    global_to_local: wp.array2d[wp.int32],
    active_dofs: wp.array[wp.int32],
    base_pose: wp.array2d[wp.float64],
    velocity: wp.array2d[wp.float64],
    inertia_upper_rows: wp.array[wp.int32],
    inertia_upper_columns: wp.array[wp.int32],
    weighted_masses: wp.array2d[wp.float64],
    gravity_world: wp.array[wp.float64],
    num_cells: wp.array[wp.int32],
    num_quadrature: wp.array[wp.int32],
    lanes_per_block: wp.array[wp.int32],
    block_dim: int,
    jacobian_first: wp.array2d[wp.float64],
    jacobian_dot_qd_first: wp.array2d[wp.float64],
    velocity_first: wp.array2d[wp.float64],
    gravity_first: wp.array2d[wp.float64],
    jacobian_second: wp.array2d[wp.float64],
    jacobian_dot_qd_second: wp.array2d[wp.float64],
    velocity_second: wp.array2d[wp.float64],
    gravity_second: wp.array2d[wp.float64],
    inertia: wp.array3d[wp.float64],
    coriolis_qd: wp.array2d[wp.float64],
    gravity_force: wp.array2d[wp.float64],
):
    """Launch floating persistent chain for a homogeneous batch.

    All worlds use the same structural dimensions and coordinate layout.

    Shared across worlds: ``global_to_local``, ``active_dofs``,
    ``inertia_upper_rows``, ``inertia_upper_columns``, ``weighted_masses``,
    ``gravity_world``, ``num_cells``, ``num_quadrature``, ``lanes_per_block``,
    ``block_dim``.

    State, computed operator, workspace and output arrays carry the world axis,
    either explicitly or flattened as documented in Args. Their values may differ by
    world.

    The launcher derives its work grid from these common dimensions and enqueues the
    homogeneous kernels on the current Warp stream.

    Args:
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
        global_to_local: Internal active-to-local link-coordinate map.
        active_dofs: Cumulative internal coordinate count by segment.
        base_pose: Batched runtime scalar-last quaternion poses.
        velocity: Batched total generalized velocities.
        inertia_upper_rows: Packed augmented upper-inertia row indices.
        inertia_upper_columns: Matching upper-inertia column indices.
        weighted_masses: Weighted spatial inertias with shape ``(S * P, 6)``
            for diagonals or ``(S * P, 36)`` for row-major full matrices.
            P includes the unit-weight link-tip slot when present.
        gravity_world: World-frame spatial gravity.
        num_cells: One-entry array containing cells per segment.
        num_quadrature: One-entry array containing quadrature points.
        lanes_per_block: One-entry array containing cooperative lanes.
        block_dim: CUDA threads per persistent block, or one on CPU.
        jacobian_first: Node mass-wrench scratch, sized by ``chain_outputs()``.
        jacobian_dot_qd_first: Node velocity-wrench scratch.
        velocity_first: Unused by this assembly; supplied for native call compatibility.
        gravity_first: Node gravity-wrench scratch.
        jacobian_second: Unused by this assembly; supplied for native call compatibility.
        jacobian_dot_qd_second: Unused by this assembly; supplied for native call compatibility.
        velocity_second: Unused by this assembly; supplied for native call compatibility.
        gravity_second: Unused by this assembly; supplied for native call compatibility.
        inertia: Batched augmented inertia output.
        coriolis_qd: Batched augmented convective-force output.
        gravity_force: Batched augmented generalized-gravity output.

    Returns:
        None. Workspaces and outputs are updated in place.
    """
    validate_history_shapes(
        joint_adjoint,
        cell_adjoint,
        velocity,
        jacobian_first,
        jacobian_dot_qd_first,
        velocity_first,
        gravity_first,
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
    data.velocity = velocity
    data.inertia_upper_rows = inertia_upper_rows
    data.inertia_upper_columns = inertia_upper_columns
    data.weighted_masses = weighted_masses
    data.gravity_world = gravity_world
    data.num_cells_array = num_cells
    data.num_quadrature_array = num_quadrature
    data.lanes_per_block = lanes_per_block
    data.jacobian_first = jacobian_first
    data.jacobian_dot_qd_first = jacobian_dot_qd_first
    data.velocity_first = velocity_first
    data.gravity_first = gravity_first
    data.jacobian_second = jacobian_second
    data.jacobian_dot_qd_second = jacobian_dot_qd_second
    data.velocity_second = velocity_second
    data.gravity_second = gravity_second
    data.inertia = inertia
    data.coriolis_qd = coriolis_qd
    data.gravity_force = gravity_force
    if velocity.device.is_cuda:
        kernel = (
            _diagonal_deferred_floating_persistent_chain_kernel
            if weighted_masses.shape[1] == SPATIAL_DIM
            else _deferred_floating_persistent_chain_kernel
        )
        wp.launch_tiled(
            kernel, dim=velocity.shape[0], inputs=[data], block_dim=block_dim
        )
        wp.launch(
            _project_floating_persistent_chain_kernel,
            dim=(
                velocity.shape[0],
                velocity.shape[1] * (velocity.shape[1] + 1) // 2
                + 2 * velocity.shape[1],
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
        wp.launch_tiled(
            kernel, dim=velocity.shape[0], inputs=[data], block_dim=block_dim
        )


scalable_floating_persistent_chain = wp.jax_callable(
    launch_homogeneous_floating_persistent_chain, num_outputs=11
)

__all__ = [
    "homogeneous_floating_persistent_chain_kernel",
    "launch_homogeneous_floating_persistent_chain",
]


__all__ += ["GVSFloatingChainData", "packed_floating_persistent_chain_kernel"]
