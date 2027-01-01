"""Submit parallel motion and dynamics stages to a CUDA stream."""

import warp as wp

from ...scheduling import commands as submit
from ...scheduling.cuda.ranges import lanes_per_world
from .. import kernels
from ..kernels.cuda import recursive as tree_kernels
from ..kernels.cuda.assembly import export_terms_cuda_kernel
from ..kernels.cuda.dense import dense_threads_per_world
from ..kernels.cuda.motion import evaluate_strain_columns_cuda_kernel
from ..workspace import _MechanicsBuffers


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
        kernels.project_sites_cuda_kernel,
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
        submit.launch(
            export_terms_cuda_kernel,
            dim=num_worlds * 32,
            inputs=[
                dynamics_workspace.terms,
                dense_stages.sites.loads,
            ],
            outputs=[group.result, group.status_codes],
            device=device,
            block_dim=32,
        )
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
    width = lanes_per_world(group.motion_workspace.motion_columns.shape[2])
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
        submit.launch(
            tree_kernels.project_inertia_rows_cuda_kernel,
            dim=(
                sites.ranges.shape[0],
                group.motion_workspace.motion_columns.shape[2],
                num_worlds,
            ),
            inputs=[group.motion_workspace, group.dynamics_workspace, sites],
            device=device,
            block_dim=32,
        )
    elimination_config = recursive_stages.elimination_config
    eliminate = tree_kernels.ELIMINATION_KERNELS[elimination_config]
    launch_width = elimination_config.launch_width(num_worlds)
    for first_branch, count in reversed(recursive_stages.blocks.levels):
        submit.launch(
            eliminate,
            dim=(count, launch_width),
            inputs=[
                *motion,
                group.dynamics_workspace,
                group.factors,
                sites,
                recursive_stages.blocks.nodes,
                recursive_stages.blocks.ranges,
                first_branch,
                group.result,
                recursive_stages.block_status_codes,
            ],
            device=device,
            block_dim=elimination_config.block_dim,
        )
    # Root branches substitute immediately in the elimination kernel.
    for first_branch, count in recursive_stages.blocks.levels[1:]:
        if group.dynamics_workspace.inertia_only:
            break
        submit.launch(
            tree_kernels.recover_branches_cuda_kernel,
            dim=(count, num_worlds),
            inputs=[
                group.factors,
                group.motion_workspace,
                recursive_stages.blocks.nodes,
                recursive_stages.blocks.ranges,
                first_branch,
                group.result,
                recursive_stages.block_status_codes,
            ],
            device=device,
            block_dim=32,
        )
    submit.launch(
        tree_kernels.finish_tree_cuda_kernel,
        dim=num_worlds,
        inputs=[recursive_stages.block_status_codes, group.result, group.status_codes],
        device=device,
        block_dim=32,
    )
