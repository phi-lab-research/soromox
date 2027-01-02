"""Submit parallel motion and dynamics stages to a CUDA stream."""

import warp as wp

from ....arrays import Parameters, State
from ...scheduling import commands as submit
from ...scheduling.cuda.layout_batches import (
    bind_layout_descriptors,
    can_batch_layouts,
    launch_layout_batch,
)
from ...scheduling.cuda.ranges import lanes_per_world
from .. import kernels
from ..kernels.cuda import independent_blocks, transfers
from ..kernels.cuda import recursive as tree_kernels
from ..kernels.cuda.dense_solve import dense_threads_per_world
from ..kernels.cuda.motion import (
    compose_block_columns_cuda_kernel,
    compose_block_poses_cuda_kernel,
    compose_terminal_motion_cuda_kernel,
    evaluate_strain_columns_cuda_kernel,
)
from ..kernels.cuda.projection import (
    project_planar_leaves_cuda_kernel,
)
from ..motion import motion_columns as allocated_columns
from ..workspace import _MechanicsBuffers
from .scheduling import bind_independent_blocks


def launch_cuda_increments(
    group: _MechanicsBuffers,
    configuration_offset: int,
    num_dofs: int,
    valid: wp.array,
    *,
    compute_bias: bool,
) -> None:
    """Evaluate independent increments for dynamics or a single frame path.

    Args:
        group: Reusable storage for the traversal.
        configuration_offset: Velocity-aligned offset in the packed inputs.
        num_dofs: Velocity width of this traversal after any column compaction.
        valid: One flag per increment and world.
        compute_bias: Include velocity and convective acceleration.

    Returns:
        None. Write local motion and validity before spatial composition.
    """
    if group.cuda_strain is not None:
        for kernel, size, inputs in group.cuda_strain.launches:
            submit.launch(
                kernel,
                dim=size,
                inputs=inputs,
                device=group.packed_params.device,
                block_dim=32,
            )
    submit.launch(
        kernels.evaluate_increments_cuda_kernel,
        dim=valid.shape,
        inputs=[
            group.packed_params,
            configuration_offset,
            num_dofs,
            group.motion_workspace,
            compute_bias,
            valid,
        ],
        device=group.packed_params.device,
        block_dim=32,
    )
    motion = group.motion_workspace
    if motion.strain_columns is not None:
        submit.launch(
            evaluate_strain_columns_cuda_kernel,
            dim=(motion.strain_columns.size, valid.shape[1]),
            inputs=[motion, group.packed_params],
            device=group.packed_params.device,
            block_dim=32,
        )


def launch_cuda_dense_motion(
    group: _MechanicsBuffers, configuration_offset: int, num_dofs: int
) -> None:
    """Compose dense poses and columns for CUDA dynamics or projection.

    Args:
        group: Bound descriptors, operands, stage storage and destinations.
        configuration_offset: Configuration start adjusted for floating coordinates.
        num_dofs: Generalized velocity width.

    Returns:
        None. Enqueue a fixed number of commands independent of refinement.
    """
    dense_stages = group.cuda_dense_stages
    dynamics_workspace = group.dynamics_workspace
    assert dense_stages is not None and dynamics_workspace is not None
    device = group.packed_params.device
    num_worlds = len(group.layout.world_ids)
    operands = [group.packed_params, configuration_offset, num_dofs]
    motion = [*operands, group.motion_workspace]
    launch_cuda_increments(
        group,
        configuration_offset,
        num_dofs,
        dense_stages.valid,
        compute_bias=not dynamics_workspace.inertia_only
        and not dynamics_workspace.gravity_only,
    )
    submit.launch(
        kernels.compose_motion_cuda_kernel,
        dim=num_worlds,
        inputs=[*motion, dynamics_workspace, dense_stages.valid, group.status_codes],
        device=device,
        block_dim=32,
    )
    submit.launch(
        kernels.compose_motion_columns_cuda_kernel,
        dim=(num_worlds, num_dofs),
        inputs=[group.motion_workspace],
        device=device,
        block_dim=32,
    )
    terminal = group.motion_workspace.terminal_nodes
    if terminal is not None:
        submit.launch(
            compose_terminal_motion_cuda_kernel,
            dim=(terminal.size, num_dofs + 1, num_worlds),
            inputs=[
                group.motion_workspace,
                not dynamics_workspace.inertia_only
                and not dynamics_workspace.gravity_only,
            ],
            device=device,
            block_dim=32,
        )


def launch_cuda_dense_dynamics(
    group: _MechanicsBuffers,
    configuration_offset: int,
    num_dofs: int,
    *,
    solve: bool = True,
) -> None:
    """Finish the requested dense dynamics operation after motion composition.

    Args:
        group: Bound descriptors, operands, stage storage and destinations.
        configuration_offset: Configuration start adjusted for floating coordinates.
        num_dofs: Generalized velocity width.
        solve: Factor the matrix for forward dynamics or a response load.

    Returns:
        None. Enqueue a fixed number of commands independent of refinement.
    """
    dense_stages = group.cuda_dense_stages
    dynamics_workspace = group.dynamics_workspace
    assert dense_stages is not None and dynamics_workspace is not None
    device = group.packed_params.device
    num_worlds = len(group.layout.world_ids)
    operands = [group.packed_params, configuration_offset, num_dofs]
    motion = [*operands, group.motion_workspace]
    submit.launch(
        project_planar_leaves_cuda_kernel
        if dense_stages.fuse_planar_motion_and_projection
        else kernels.project_sites_cuda_kernel,
        dim=(dense_stages.sites.loads.shape[0], num_worlds),
        inputs=[*motion, dynamics_workspace, dense_stages.sites],
        device=device,
        block_dim=32,
    )
    submit.launch(
        kernels.assemble_terms_cuda_kernel,
        dim=(
            dense_stages.num_inertia_tiles
            if dynamics_workspace.inertia_only
            else dense_stages.assembly_size,
            num_worlds,
        ),
        inputs=[
            num_dofs,
            dense_stages.sites,
            dynamics_workspace,
        ],
        device=device,
        block_dim=32,
    )
    if not solve:
        return
    threads_per_world = dense_threads_per_world(num_dofs)
    submit.launch(
        kernels.solve_forward_dynamics_cuda_kernel,
        dim=num_worlds * threads_per_world,
        inputs=[
            *operands,
            threads_per_world,
            dynamics_workspace.terms,
            dynamics_workspace.inertia_only,
            dense_stages.sites.loads,
        ],
        outputs=[group.result, group.status_codes],
        device=device,
        block_dim=32,
    )


def launch_cuda_tree_motion(
    group: _MechanicsBuffers, configuration_offset: int, num_dofs: int
) -> None:
    """Compose recursive poses and compact columns along CUDA branches.

    Args:
        group: One homogeneous group and its recursive workspace.
        configuration_offset: Velocity-aligned configuration start.
        num_dofs: Generalized velocity width.

    Returns:
        None. Initialize terms and write motion in parent order.
    """
    recursive_stages = group.cuda_recursive_stages
    assert recursive_stages is not None
    device = group.packed_params.device
    num_worlds = len(group.layout.world_ids)
    motion = [
        group.packed_params,
        configuration_offset,
        num_dofs,
        group.motion_workspace,
    ]
    launch_cuda_increments(
        group,
        configuration_offset,
        num_dofs,
        recursive_stages.valid,
        compute_bias=not group.dynamics_workspace.inertia_only,
    )
    submit.launch(
        tree_kernels.initialize_tree_cuda_kernel,
        dim=num_worlds,
        inputs=[
            *motion,
            group.dynamics_workspace,
            recursive_stages.valid,
            recursive_stages.fixed_sites,
            group.status_codes,
        ],
        device=device,
        block_dim=32,
    )
    if recursive_stages.parallel_spatial_columns:
        submit.launch(
            compose_block_poses_cuda_kernel,
            dim=num_worlds,
            inputs=[group.motion_workspace, not group.dynamics_workspace.inertia_only],
            device=device,
            block_dim=32,
        )
        submit.launch(
            compose_block_columns_cuda_kernel,
            dim=(num_dofs, num_worlds),
            inputs=[group.motion_workspace],
            device=device,
            block_dim=32,
        )
        return
    width = lanes_per_world(allocated_columns(group.motion_workspace).shape[2])
    for first_branch, count in recursive_stages.motion.levels:
        submit.launch(
            tree_kernels.compose_branches_cuda_kernel,
            dim=(count, num_worlds, width),
            inputs=[
                group.motion_workspace,
                group.factors,
                recursive_stages.prefixes,
                recursive_stages.motion.nodes,
                recursive_stages.motion.ranges,
                first_branch,
                not group.dynamics_workspace.inertia_only,
                width,
            ],
            device=device,
            block_dim=32,
        )


def launch_cuda_tree_dynamics(
    group: _MechanicsBuffers, configuration_offset: int, num_dofs: int
) -> None:
    """Project sites and eliminate blocks from composed CUDA motion.

    Args:
        group: One homogeneous group and its recursive workspace.
        configuration_offset: Velocity-aligned configuration start.
        num_dofs: Generalized velocity width.

    Returns:
        None. Write accelerations, status and reusable factors.
    """
    recursive_stages = group.cuda_recursive_stages
    assert recursive_stages is not None
    device = group.packed_params.device
    num_worlds = len(group.layout.world_ids)
    motion = [
        group.packed_params,
        configuration_offset,
        num_dofs,
        group.motion_workspace,
    ]
    sites = recursive_stages.projected_sites
    if sites.ranges is not None:
        submit.launch(
            tree_kernels.project_block_sites_cuda_kernel,
            dim=(sites.ranges.shape[0], num_worlds),
            inputs=[*motion, group.dynamics_workspace, sites],
            device=device,
            block_dim=32,
        )
        if sites.active_columns.size:
            submit.launch(
                tree_kernels.project_block_columns_cuda_kernel,
                dim=(sites.active_columns.size, num_worlds),
                inputs=[
                    group.packed_params,
                    group.motion_workspace,
                    group.dynamics_workspace,
                    sites,
                ],
                device=device,
                block_dim=32,
            )
    if recursive_stages.independent_entries is not None:
        row, (entries, threads) = bind_independent_blocks(group)
        submit.launch(
            independent_blocks.assemble_independent_cuda_kernel,
            dim=entries,
            inputs=[row],
            device=device,
            block_dim=32,
        )
        submit.launch(
            independent_blocks.solve_kernel(row.factors.shape[2], packed=False),
            dim=threads,
            inputs=[row],
            device=device,
            block_dim=32,
        )
        if recursive_stages.sole_independent_block:
            return
    if recursive_stages.blocks.levels:
        _launch_coupled_blocks(group, motion)
    submit.launch(
        tree_kernels.finish_tree_cuda_kernel,
        dim=num_worlds,
        inputs=[recursive_stages.block_status_codes, group.result, group.status_codes],
        device=device,
        block_dim=32,
    )


def _launch_coupled_blocks(
    mechanics_buffers: _MechanicsBuffers, motion_inputs: list
) -> None:
    """Eliminate branches inward and recover the child accelerations.

    Args:
        mechanics_buffers: Recursive workspace for a coupled layout.
        motion_inputs: Packed motion inputs for the elimination pass.

    Returns:
        None. Store local factors and block status codes.
    """
    recursive_stages = mechanics_buffers.cuda_recursive_stages
    sites = recursive_stages.projected_sites
    device = mechanics_buffers.packed_params.device
    num_worlds = len(mechanics_buffers.layout.world_ids)
    elimination_config = recursive_stages.elimination_config
    eliminate = tree_kernels.ELIMINATION_KERNELS[elimination_config]
    launch_width = elimination_config.launch_width(num_worlds)
    for first_branch, count in reversed(recursive_stages.blocks.levels):
        submit.launch(
            eliminate,
            dim=(count, launch_width),
            inputs=[
                *motion_inputs,
                mechanics_buffers.dynamics_workspace,
                mechanics_buffers.factors,
                sites,
                recursive_stages.blocks.nodes,
                recursive_stages.blocks.ranges,
                first_branch,
                mechanics_buffers.result,
                recursive_stages.block_status_codes,
            ],
            device=device,
            block_dim=elimination_config.block_dim,
        )
    recovery_width = elimination_config.recovery_width(num_worlds)
    # Root branches substitute immediately in the elimination kernel.
    for first_branch, count in recursive_stages.blocks.levels[1:]:
        if mechanics_buffers.dynamics_workspace.inertia_only:
            break
        submit.launch(
            tree_kernels.recover_branches_cuda_kernel,
            dim=(count, recovery_width),
            inputs=[
                mechanics_buffers.factors,
                mechanics_buffers.motion_workspace,
                recursive_stages.blocks.nodes,
                recursive_stages.blocks.ranges,
                first_branch,
                elimination_config.groups,
                mechanics_buffers.result,
                recursive_stages.block_status_codes,
            ],
            device=device,
            block_dim=32,
        )


def try_launch_batched_forward_dynamics(
    buffers_by_model: dict,
    params: Parameters,
    state: State,
    loads: dict | wp.array | None,
    outputs: dict,
    codes: wp.array,
    launches: tuple,
) -> bool:
    """Bind heterogeneous stage transfers around a shared CUDA solve.

    Args:
        buffers_by_model: Mechanical buffers in model order.
        params: Physical fields for the current step.
        state: Trial or accepted working fields.
        loads: Generalized forces by model.
        outputs: Validated stage accelerations.
        codes: Scratch diagnostics in caller order.
        launches: Prebound stages for the entire mechanical batch.

    Returns:
        Whether all layouts, including their transfers, ran in the batch.
        Layouts needing an extra impedance correction use the usual sequence.
    """
    if not can_batch_layouts(state) or not isinstance(loads, dict):
        return False
    if any(
        (buffers.cuda_dense_stages is None and buffers.cuda_recursive_stages is None)
        or buffers.impedance_workspace is not None
        or loads[model].dtype != wp.float64
        or outputs[model].dtype != wp.float64
        for model, buffers in buffers_by_model.items()
    ):
        return False

    launch_packed_dynamics(
        buffers_by_model, params, state, loads, outputs, codes, launches
    )
    return True


def launch_packed_dynamics(
    buffers_by_model: dict,
    params: Parameters,
    state: State,
    loads: dict | None,
    outputs: dict,
    codes: wp.array,
    launches: tuple,
) -> None:
    """Bind a single gather and export around the complete mixed assembly.

    Args:
        buffers_by_model: All participating layouts.
        params: Editable physical fields.
        state: Public state or integrator working state.
        loads: Forces for a step, absent for the four terms.
        outputs: Validated caller destinations.
        codes: Global diagnostics.
        launches: Shared motion, assembly and optional solve.

    Returns:
        None. Retain the views for command replay.
    """
    device = state.runtime.device
    descriptor = (
        transfers.DynamicsTransferBuffers32
        if state.runtime.dtype == "float32"
        else transfers.DynamicsTransferBuffers64
    )
    if loads is None:
        descriptor = (
            transfers.TermsTransferBuffers32
            if state.runtime.dtype == "float32"
            else transfers.TermsTransferBuffers64
        )
    tables = submit.current_tables()
    local_codes = tables.local_solve_codes if loads is not None else None
    reuse_fields = local_codes is not None
    descriptors = []
    sizes = []
    counts = []
    for model, buffers in buffers_by_model.items():
        transfer = descriptor()
        transfer.fields = submit.fields(buffers.bind_params, params)
        transfer.q = state[model].q
        transfer.v = state[model].v
        transfer.load = loads[model] if loads is not None else transfer.v
        transfer.config_start = buffers.config_start
        transfer.operands = buffers.packed_params
        if loads is None:
            dest = outputs[model]
            transfer.result = buffers.dynamics_workspace.terms
            transfer.inertia_matrix = dest.inertia_matrix.reshape(
                (len(transfer.q), transfer.v.shape[1] ** 2)
            )
            transfer.coriolis_force = dest.coriolis_force
            transfer.gravity_force = dest.gravity_force
            transfer.passive_force = dest.passive_force
        else:
            transfer.result = buffers.result
            if outputs[model] is not buffers.result:
                transfer.acceleration = outputs[model]
        transfer.world_ids = buffers.world_ids
        transfer.status = buffers.status_codes
        descriptors.append(transfer)
        blocks = 3 if reuse_fields else transfer.fields.size + 3
        sizes.append(blocks * transfer.world_ids.size)
        counts.append(
            transfer.world_ids.size if loads is not None else transfer.result.size
        )

    table = bind_layout_descriptors(descriptor, descriptors, device)
    if reuse_fields and not tables.pack_physical_fields:
        # Both alternating steps consume the same physical rows. Refresh them
        # once at rollout entry, including on every captured replay.
        with submit.prepare(tables) as packing:
            launch_layout_batch(
                transfers.gather_dynamics_inputs_cuda_kernel,
                table,
                [row.fields.size * row.world_ids.size for row in descriptors],
                device,
                False,
                True,
                False,
            )
        tables.pack_physical_fields = packing
    launch_layout_batch(
        transfers.gather_dynamics_inputs_cuda_kernel,
        table,
        sizes,
        device,
        loads is not None,
        not reuse_fields,
        True,
    )
    for kernel, size, inputs in launches:
        submit.launch(kernel, dim=size, inputs=inputs, device=device, block_dim=32)
    if local_codes is not None:
        # The single Euler stage consumes the solver result before it can
        # be overwritten. Its commit also handles the solver status.
        for model, buffers in buffers_by_model.items():
            assert outputs[model] is buffers.result
            local_codes[model] = buffers.status_codes
        return
    launch_layout_batch(
        transfers.scatter_accelerations_cuda_kernel
        if loads is not None
        else transfers.export_dynamics_terms_cuda_kernel,
        table,
        counts,
        device,
        codes,
    )
