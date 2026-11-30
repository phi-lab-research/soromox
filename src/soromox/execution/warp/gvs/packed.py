"""Native per-world descriptors for mixed fixed and floating GVS chains.

Each descriptor references caller-owned array views for one world. Chain work maps
select column ranges; projection maps select compact ranges of output entries. The caller
keeps all referenced allocations alive.
"""

from collections.abc import Iterable
from operator import index

import warp as wp

from ._dynamics import make_chain_sweep, make_projection_at


@wp.struct
class GVSMixedChainData:
    """GVS chain buffers for a world with either a fixed or floating base.

    Array fields are non-owning views; the caller must keep their allocations alive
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


def _make_packed_sweep_at(floating: bool | None, defer_projection: bool) -> wp.Function:
    """Bind descriptor fields for the recursive sweep.

    Args:
        floating: True for a floating root, False for a fixed root, or None
            for runtime root selection.
        defer_projection: Whether to generate a sweep with one thread per column
            that writes histories for a separate projection launch. False uses
            lane striding and assembles outputs inside the sweep.

    Returns:
        Warp function accepting a world descriptor, lane or column index, and
        root-kind flag, with descriptor fields bound to the shared sweep.
    """
    sweep = make_chain_sweep(
        False,
        floating,
        defer_projection=defer_projection,
        parallel_columns=defer_projection,
    )

    @wp.func
    def sweep_at(data: GVSMixedChainData, lane: int, floating_root: bool):
        """Evaluate one lane using the selected root's gravity convention.

        Args:
            data: One world's chain inputs, histories and output buffers.
            lane: Global column index for a deferred sweep, or cooperative lane
                index for an inline sweep.
            floating_root: Whether to use floating-root coordinates and world
                gravity. Must match the factory's root kind when specialized.

        Returns:
            None. Writes the lane's wrench histories and, for inline execution,
            the corresponding mass and force outputs in place.
        """
        gravity = data.gravity_base
        if floating_root:
            gravity = data.gravity_world
        sweep(
            0,
            lane,
            floating_root,
            data.base_pose,
            data.qd,
            data.global_to_local,
            data.active_dofs,
            data.weighted_masses,
            gravity,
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

    return sweep_at


def _make_packed_mixed_chain_kernel(defer_projection: bool) -> wp.Kernel:
    """Build packed chain kernels for CPU and CUDA execution.

    Args:
        defer_projection: Whether to generate a CUDA sweep with independent
            column tiles and runtime root selection. False generates an inline
            sweep with root specialization.

    Returns:
        Warp kernel accepting world descriptors, work items and root-kind flags.
        Deferred execution writes histories for a subsequent projection launch;
        inline execution also writes the mass and force outputs.
    """
    mixed_at = _make_packed_sweep_at(None, defer_projection)
    fixed_at = _make_packed_sweep_at(False, defer_projection)
    floating_at = _make_packed_sweep_at(True, defer_projection)

    @wp.kernel(enable_backward=False, module="unique")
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
        Each block evaluates one work item; deferred tiles may end in a partial block.
        Use the same block size as the arrays' ``lanes_per_block[0]``.

        Args:
            world_data: Device array of per-world data views, including caller-owned
                outputs and workspaces. Keep every referenced allocation alive.
            work_items: Inline variants use ``(world, 0, 0)`` entries. Deferred
                variants use column ranges from ``make_packed_chain_sweep_work``.
            is_floating: One INT32 flag per world; zero selects the fixed-base
                recurrence and one selects the floating-base recurrence.

        Returns:
            None. The inline variant writes outputs and histories; the deferred
            variant writes composite histories for a subsequent projection launch.
        """
        item, lane = wp.tid()
        work = work_items[item]
        world = work[0]
        if wp.static(defer_projection):
            lane += work[1]
            if lane >= work[2]:
                return
        data = world_data[world]
        floating = is_floating[world] != 0
        if wp.static(defer_projection):
            mixed_at(data, lane, floating)
        else:
            if floating:
                floating_at(data, lane, True)
            else:
                fixed_at(data, lane, False)

    return packed_mixed_chain_kernel


packed_mixed_chain_kernel = _make_packed_mixed_chain_kernel(False)
packed_mixed_chain_sweep_kernel = _make_packed_mixed_chain_kernel(True)
_fixed_projection_at = make_projection_at(GVSMixedChainData, False)
_floating_projection_at = make_projection_at(GVSMixedChainData, True)
_PROJECTION_BLOCK_DIM = 128


@wp.kernel(enable_backward=False)
def packed_mixed_chain_projection_kernel(
    world_data: wp.array[GVSMixedChainData],
    work_items: wp.array[wp.vec3i],
    is_floating: wp.array[wp.int32],
):
    """Project compact tiles of output entries for differently sized worlds.

    Each work triple is ``(world, first_entry, end_entry)`` with at most 128
    entries. Launch over ``(len(work_items), 128)`` with 128 threads per block
    after ``packed_mixed_chain_sweep_kernel``. Entries enumerate the upper mass
    triangle, then convective and gravity forces. Each selected output entry
    must occur exactly once in the work map.

    Args:
        world_data: Device array of world descriptors with completed composite
            wrench histories and writable mass and force output buffers.
        work_items: INT32 triples ``(world, first_entry, end_entry)`` with an
            exclusive end, prepared by ``make_packed_chain_projection_work``.
            Each tile covers at most 128 entries for its world's velocity count.
        is_floating: INT32 flag per descriptor: zero for a fixed root and one
            for a floating root, including its six velocity coordinates.

    Returns:
        None. Writes the selected mass-matrix entries and their symmetric
        counterparts, convective forces and gravity forces in place.
    """
    tile, lane = wp.tid()
    work = work_items[tile]
    item = work[1] + lane
    if item < work[2]:
        data = world_data[work[0]]
        if is_floating[work[0]] == 0:
            _fixed_projection_at(data, 0, item)
        else:
            _floating_projection_at(data, 0, item)


def make_packed_chain_sweep_work(
    velocity_counts: Iterable[int], block_dim: int = 64
) -> list[tuple[int, int, int]]:
    """Prepare independent column tiles for the recursive sweep.

    Args:
        velocity_counts: Generalized velocity counts, including floating roots.
        block_dim: Sweep launch size. Use one for CPU, or a multiple of 32 from
            32 through 256 for CUDA. It must match the launcher's block_dim.

    Returns:
        ``(world, first_column, end_column)`` triples for a caller-owned INT32
        Warp work array. Columns include the mass matrix and two force vectors.
        CPU gets one entry per world; CUDA can spread one world over many blocks.
        Call once during setup, outside numerical evaluation and graph capture.
    """
    block_dim = index(block_dim)
    if block_dim != 1 and (block_dim < 32 or block_dim > 256 or block_dim % 32):
        raise ValueError(
            "Sweep block_dim must be 1 or a multiple of 32 from 32 through 256"
        )
    result = []
    for world, count in enumerate(velocity_counts):
        count = index(count)
        if count < 0:
            raise ValueError("Velocity counts must be nonnegative")
        columns = count + 2
        width = columns if block_dim == 1 else block_dim
        result.extend(
            (world, first, min(first + width, columns))
            for first in range(0, columns, width)
        )
    return result


def make_packed_chain_projection_work(
    velocity_counts: Iterable[int],
) -> list[tuple[int, int, int]]:
    """Prepare compact projection tiles once, before numerical evaluation.

    Args:
        velocity_counts: Nonnegative generalized velocity count per descriptor,
            including the six root velocities for floating worlds.

    Returns:
        List of ``(world, first_entry, end_entry)`` integer triples. Copy it to a
        caller-owned ``wp.array(dtype=wp.vec3i)`` on the descriptors' device and
        keep that array alive for every launch or captured graph. No device work is
        performed here. Each tile covers at most 128 output entries.
    """
    result = []
    for world, count in enumerate(velocity_counts):
        count = index(count)
        if count < 0:
            raise ValueError("Velocity counts must be nonnegative")
        entries = count * (count + 1) // 2 + 2 * count
        result.extend(
            (world, first, min(first + _PROJECTION_BLOCK_DIM, entries))
            for first in range(0, entries, _PROJECTION_BLOCK_DIM)
        )
    return result


def launch_packed_mixed_chain(
    world_data: wp.array,
    work_items: wp.array,
    is_floating: wp.array,
    projection_work_items: wp.array | None,
    *,
    block_dim: int = 64,
) -> None:
    """Assemble fixed/floating packed worlds with parallel CUDA projection.

    Args:
        world_data: Caller-owned ``GVSMixedChainData`` array. Descriptors reference
            one-world views of all operators, histories and outputs.
        work_items: Caller-owned column tiles from
            ``make_packed_chain_sweep_work(velocity_counts, block_dim)``.
        is_floating: INT32 root-kind flag indexed by descriptor world.
        projection_work_items: Caller-owned tiles from
            ``make_packed_chain_projection_work``. Select the same worlds as
            ``work_items``; either work map may be reordered independently.
            Unselected worlds must occur in neither map. Ignored on CPU, where
            callers may pass None.
        block_dim: CUDA lanes per sweep, a multiple of 32 from 32 through 256.
            Every selected descriptor's ``lanes_per_block[0]`` must match.
            CPU execution requires one lane and uses inline projection.

    Returns:
        None. Updates histories and mass/force outputs in place. Performs no
        allocation or host/device copies and is safe inside CUDA graph capture.
        Homogeneous and heterogeneous batches use the same compact work maps.
    """
    device = world_data.device
    block_dim = index(block_dim)
    if device.is_cuda:
        if block_dim < 32 or block_dim > 256 or block_dim % 32:
            raise ValueError(
                "Packed CUDA chain block_dim must be a multiple of 32 from 32 through 256"
            )
        kernel = packed_mixed_chain_sweep_kernel
    else:
        if block_dim != 1:
            raise ValueError("Packed CPU chain block_dim must be 1")
        kernel = packed_mixed_chain_kernel
    if work_items.size == 0:
        return
    wp.launch_tiled(
        kernel,
        dim=work_items.size,
        inputs=[world_data, work_items, is_floating],
        block_dim=block_dim,
        device=device,
    )
    if device.is_cuda:
        wp.launch(
            packed_mixed_chain_projection_kernel,
            dim=(projection_work_items.size, _PROJECTION_BLOCK_DIM),
            inputs=[world_data, projection_work_items, is_floating],
            block_dim=_PROJECTION_BLOCK_DIM,
            device=device,
        )
