# ruff: noqa: I001, UP018
"""Runtime-sized persistent whole-chain GVS dynamics kernel."""

from __future__ import annotations

import warp as wp

from soromox.execution.warp.gvs.recursive import (
    make_recursive_chain,
    split_chain_for_shape,
    validate_history_shapes,
)

wp.set_module_options({"enable_backward": False})


SPATIAL_DIM = 6


def _make_persistent_chain_at(
    diagonal: bool, columns: str = "all", homogeneous: bool = False
) -> wp.Function:
    """Bind the common recursive sweep to this root and inertia layout."""
    sweep = make_recursive_chain(diagonal, False, columns, homogeneous)

    @wp.func
    def persistent_chain_at(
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
        qd: wp.array2d[wp.float64],
        inertia_upper_rows: wp.array[wp.int32],
        inertia_upper_columns: wp.array[wp.int32],
        weighted_masses: wp.array2d[wp.float64],
        gravity_base: wp.array[wp.float64],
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
            joint_adjoint,
            qd,
            weighted_masses,
            gravity_base,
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

    return persistent_chain_at


persistent_chain_at = _make_persistent_chain_at(False)
_diagonal_persistent_chain_at = _make_persistent_chain_at(True, homogeneous=True)


@wp.struct
class GVSChainData:
    """Fixed-base GVS chain inputs, propagation workspaces and dynamics outputs.

    Array fields are non-owning views; the caller must retain their allocations
    for every launch and captured graph. Homogeneous kernels receive this struct
    directly with batched fields spanning E worlds and shared structural fields.
    Packed kernels select it from a device array with E = 1 per descriptor; each
    descriptor may have its own structural dimensions and parameter values.

    Attributes:
        joint_adjoint: Flattened joint inverse adjoints.
        joint_adjoint_dot: Flattened joint-adjoint derivatives.
        joint_tangent: Joint tangents in active coordinates.
        joint_tangent_dot_qd: Joint tangent-derivative actions.
        joint_velocity: Joint spatial velocities.
        cell_adjoint: Flattened cell inverse adjoints.
        cell_tangent_local: Cell tangents in padded local coordinates.
        cell_link_velocity: Cell link velocities.
        cell_step_velocity: Cell Magnus-step velocities.
        cell_tangent_velocity_dot: Cell tangent-derivative actions.
        global_to_local: Active-to-local link-coordinate map.
        active_dofs: Cumulative active coordinate count by segment.
        qd: Batched generalized velocities.
        inertia_upper_rows: Packed upper-inertia row indices.
        inertia_upper_columns: Packed upper-inertia column indices.
        weighted_masses: Weighted spatial inertias with shape ``(S * P, 6)``
            for diagonals or ``(S * P, 36)`` for row-major full matrices.
            P includes the unit-weight link-tip slot when present.
        gravity_base: Base-frame gravity.
        num_cells_array: One-entry array containing cells per segment.
        num_quadrature_array: One-entry array containing quadrature count.
        lanes_per_block: One-entry array containing active cooperative lanes.
        jacobian_first: Node inertia-action history, sized by ``chain_outputs()``.
        jacobian_dot_qd_first: Node velocity-force history.
        velocity_first: Reserved native workspace; the sweep carries velocity in registers.
        gravity_first: Node gravity-wrench history.
        jacobian_second: Reserved native workspace.
        jacobian_dot_qd_second: Reserved native workspace.
        velocity_second: Reserved native workspace.
        gravity_second: Reserved native workspace.
        inertia: Batched inertia output.
        coriolis_qd: Batched convective-force output.
        gravity_force: Batched generalized-gravity output.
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
    inertia_upper_rows: wp.array[wp.int32]
    inertia_upper_columns: wp.array[wp.int32]
    weighted_masses: wp.array2d[wp.float64]
    gravity_base: wp.array[wp.float64]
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


def _make_homogeneous_persistent_chain_kernel(
    chain_at: wp.Function, forces: bool = False
) -> wp.Kernel:
    """Create a homogeneous entry kernel for one inertia implementation.

    Args:
        chain_at: Fixed-base Warp chain function with the shared traversal
            signature and the desired inertia implementation.
        forces: Use a linear launch with one thread per force column and world.

    Returns:
        A Warp kernel accepting ``GVSChainData``, registered in its own module
        and executing the supplied chain function once per environment.
    """

    @wp.kernel(enable_backward=False, module="unique")
    def homogeneous_persistent_chain_kernel(data: GVSChainData):
        """Assemble dynamics for a homogeneous batch of fixed-base chains.

        All worlds use the same structural dimensions and coordinate layout. Dimensions:
        E = worlds, B = threads per block.

        Shared across worlds: ``global_to_local``, ``active_dofs``,
        ``inertia_upper_rows``, ``inertia_upper_columns``, ``weighted_masses``,
        ``gravity_base``, ``num_cells_array``, ``num_quadrature_array``,
        ``lanes_per_block``.

        State, computed operator, workspace and output arrays carry the world axis,
        either explicitly or flattened as documented by the struct. Values may differ by
        world.

        Launch with ``wp.launch_tiled(..., dim=E, block_dim=B)``. Set
        ``lanes_per_block[0] = B``; each block handles one world. Force-only
        variants instead use ``wp.launch(dim=2 * E, block_dim=128)``: the first
        E threads handle velocity forces and the next E handle gravity.

        Args:
            data: Shared GVSChainData layout referencing the complete homogeneous
                batch (E worlds). See the struct for field shapes and ownership.

        Returns:
            None. Workspaces and outputs are updated in place.
        """
        environment = int(0)
        lane = int(0)
        if wp.static(forces):
            thread = wp.tid()
            # Group the same force column across worlds to avoid divergent
            # velocity/gravity branches within each warp.
            environment = thread % data.qd.shape[0]
            lane = thread // data.qd.shape[0]
        else:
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
            data.qd,
            data.inertia_upper_rows,
            data.inertia_upper_columns,
            data.weighted_masses,
            data.gravity_base,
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

    return homogeneous_persistent_chain_kernel


homogeneous_persistent_chain_kernel = _make_homogeneous_persistent_chain_kernel(
    _make_persistent_chain_at(False, homogeneous=True)
)
_diagonal_homogeneous_persistent_chain_kernel = (
    _make_homogeneous_persistent_chain_kernel(_diagonal_persistent_chain_at)
)


_mass_persistent_chain_kernel = _make_homogeneous_persistent_chain_kernel(
    _make_persistent_chain_at(False, "mass"), forces=False
)
_forces_persistent_chain_kernel = _make_homogeneous_persistent_chain_kernel(
    _make_persistent_chain_at(False, "forces"), forces=True
)
_diagonal_mass_persistent_chain_kernel = _make_homogeneous_persistent_chain_kernel(
    _make_persistent_chain_at(True, "mass"), forces=False
)
_diagonal_forces_persistent_chain_kernel = _make_homogeneous_persistent_chain_kernel(
    _make_persistent_chain_at(True, "forces"), forces=True
)


@wp.kernel(enable_backward=False)
def packed_persistent_chain_kernel(
    world_data: wp.array[GVSChainData], work_items: wp.array[wp.vec3i]
):
    """Traverse one full serial GVS chain per cooperative block using packed world data.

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
    persistent_chain_at(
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
        data.qd,
        data.inertia_upper_rows,
        data.inertia_upper_columns,
        data.weighted_masses,
        data.gravity_base,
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


def launch_homogeneous_persistent_chain(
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
    qd: wp.array2d[wp.float64],
    inertia_upper_rows: wp.array[wp.int32],
    inertia_upper_columns: wp.array[wp.int32],
    weighted_masses: wp.array2d[wp.float64],
    gravity_base: wp.array[wp.float64],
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
    """Launch persistent chain for a homogeneous batch.

    All worlds use the same structural dimensions and coordinate layout.

    Shared across worlds: ``global_to_local``, ``active_dofs``,
    ``inertia_upper_rows``, ``inertia_upper_columns``, ``weighted_masses``,
    ``gravity_base``, ``num_cells``, ``num_quadrature``, ``lanes_per_block``,
    ``block_dim``.

    State, computed operator, workspace and output arrays carry the world axis,
    either explicitly or flattened as documented in Args. Their values may differ by
    world.

    The launcher derives its work grid from these common dimensions and enqueues the
    homogeneous kernels on the current Warp stream.

    The caller must first populate the joint and cell operator buffers using
    :func:`launch_homogeneous_cooperative_joint_terms` (or :func:`launch_homogeneous_joint_terms`) and
    :func:`launch_homogeneous_cell_terms`. All inputs and outputs are Warp arrays and all
    scratch/output buffers are caller-owned, so repeated launches can be
    captured in a larger CUDA graph without allocation.

    Args:
        joint_adjoint: Flattened joint adjoints.
        joint_adjoint_dot: Flattened time derivatives of joint adjoints.
        joint_tangent: Joint tangents expressed in active coordinates.
        joint_tangent_dot_qd: Joint tangent-derivative actions.
        joint_velocity: Joint spatial velocities.
        cell_adjoint: Flattened link-cell adjoints.
        cell_tangent_local: Link-cell tangents in padded local coordinates.
        cell_link_velocity: Link velocities evaluated per cell.
        cell_step_velocity: Magnus-step velocities evaluated per cell.
        cell_tangent_velocity_dot: Link tangent-derivative actions per cell.
        global_to_local: Per-segment active-to-local link-coordinate map.
        active_dofs: Cumulative active coordinate count after each segment.
        qd: FP64 active velocities with shape ``(batch_size, num_dofs)``.
        inertia_upper_rows: Row indices of the packed upper inertia triangle.
        inertia_upper_columns: Column indices of the packed upper triangle.
        weighted_masses: Weighted spatial inertias with shape ``(S * P, 6)``
            for diagonals or ``(S * P, 36)`` for row-major full matrices.
            P includes the unit-weight link-tip slot when present.
        gravity_base: Gravity acceleration expressed in the base frame.
        num_cells: One-entry INT32 array containing cells per segment.
        num_quadrature: One-entry INT32 array containing interior quadrature
            points per segment.
        lanes_per_block: One-entry INT32 array containing cooperative lanes.
        block_dim: CUDA threads in the cooperative persistent block.
        jacobian_first: Preallocated node-history Jacobian buffer; use ``chain_outputs()``.
        jacobian_dot_qd_first: Preallocated node-history bias acceleration buffer.
        velocity_first: Preallocated node-history spatial velocity buffer.
        gravity_first: Preallocated node-history gravity buffer.
        jacobian_second: Second preallocated ping-pong Jacobian buffer.
        jacobian_dot_qd_second: Second ping-pong derivative buffer.
        velocity_second: Second ping-pong spatial-velocity buffer.
        gravity_second: Second ping-pong local-gravity buffer.
        inertia: Preallocated batched inertia output.
        coriolis_qd: Preallocated batched convective-force output.
        gravity_force: Preallocated batched generalized-gravity output.

    Returns:
        None. Workspaces and outputs are updated in place.
    """

    validate_history_shapes(
        joint_adjoint,
        cell_adjoint,
        qd,
        jacobian_first,
        jacobian_dot_qd_first,
        velocity_first,
        gravity_first,
    )
    data = GVSChainData()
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
    data.qd = qd
    data.inertia_upper_rows = inertia_upper_rows
    data.inertia_upper_columns = inertia_upper_columns
    data.weighted_masses = weighted_masses
    data.gravity_base = gravity_base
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
    if qd.device.is_cuda and split_chain_for_shape(qd.shape[0], qd.shape[1]):
        mass_kernel = (
            _diagonal_mass_persistent_chain_kernel
            if weighted_masses.shape[1] == SPATIAL_DIM
            else _mass_persistent_chain_kernel
        )
        force_kernel = (
            _diagonal_forces_persistent_chain_kernel
            if weighted_masses.shape[1] == SPATIAL_DIM
            else _forces_persistent_chain_kernel
        )
        wp.launch_tiled(
            mass_kernel, dim=qd.shape[0], inputs=[data], block_dim=block_dim
        )
        wp.launch(force_kernel, dim=2 * qd.shape[0], inputs=[data], block_dim=128)
    else:
        kernel = (
            _diagonal_homogeneous_persistent_chain_kernel
            if weighted_masses.shape[1] == SPATIAL_DIM
            else homogeneous_persistent_chain_kernel
        )
        wp.launch_tiled(kernel, dim=qd.shape[0], inputs=[data], block_dim=block_dim)


scalable_persistent_chain = wp.jax_callable(
    launch_homogeneous_persistent_chain, num_outputs=11
)


__all__ = ["launch_homogeneous_persistent_chain", "homogeneous_persistent_chain_kernel"]


__all__ += ["GVSChainData", "packed_persistent_chain_kernel"]
