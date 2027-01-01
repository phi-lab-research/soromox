"""Bind CUDA launches across compatible stages of different model layouts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import warp as wp

from ...scheduling.cuda.ranges import aligned_thread_count, lanes_per_world
from ..kernels.cuda import batches, tree_batches
from ..kernels.cuda.dense import dense_threads_per_world
from ..kernels.cuda.recursive import PACKED_ELIMINATION_KERNELS
from ..motion import motion_columns as allocated_columns

if TYPE_CHECKING:
    from ..workspace import _MechanicsBuffers


@dataclass(frozen=True)
class CudaMechanicsBatch:
    """Static CUDA launches shared by different model layouts.

    Attributes:
        launches: Kernel, work count and bound inputs for each stage.
        num_terms: Total requested entries over all dense worlds.
    """

    launches: tuple[tuple[wp.Kernel, int, list], ...]
    num_terms: int


def bind_cuda_assembly(
    groups: list[_MechanicsBuffers], solve: bool
) -> CudaMechanicsBatch | None:
    """Bind dense work by stage, keeping cooperative systems warp aligned.

    Args:
        groups: Dense CUDA workspaces in runtime order.
        solve: Factor the inertia for forward dynamics.

    Returns:
        Prebound launches, or None for an independent layout.
    """
    if len(groups) < 2:
        return None
    device = groups[0].packed_params.device
    descriptors = []
    sizes = []
    for group in groups:
        model = group.layout.model
        stages = group.cuda_dense_stages
        assert stages is not None
        row = batches.AssemblyGroup()
        row.operands = group.packed_params
        row.num_dofs = model.num_generalized_velocities
        row.offset = (
            group.config_start + model.num_generalized_coordinates - row.num_dofs
        )
        row.motion = group.motion_workspace
        row.dynamics = group.dynamics_workspace
        row.sites = stages.sites
        row.valid = stages.valid
        row.status = group.status_codes
        row.result = group.result
        width = dense_threads_per_world(model.num_generalized_velocities)
        row.lanes = width
        descriptors.append(row)
        count = len(group.layout.world_ids)
        sizes.append(
            (
                stages.valid.size,
                row.motion.strain_columns.size * count
                if row.motion.strain_columns is not None
                else 0,
                count,
                model.num_generalized_velocities * count,
                row.motion.terminal_nodes.size * (row.num_dofs + 1) * count
                if row.motion.terminal_nodes is not None
                else 0,
                stages.sites.loads.shape[0] * count,
                stages.assembly_size * count,
                aligned_thread_count(count, width) if solve else 0,
            )
        )
    table = wp.array(descriptors, dtype=batches.AssemblyGroup, device=device)
    kernels = (
        batches.evaluate_increments_groups_cuda_kernel,
        batches.evaluate_groups_columns_cuda_kernel,
        batches.compose_poses_groups_cuda_kernel,
        batches.compose_columns_groups_cuda_kernel,
        batches.compose_terminal_groups_cuda_kernel,
        batches.project_groups_cuda_kernel,
        batches.assemble_groups_cuda_kernel,
        batches.solve_dense_groups_cuda_kernel,
    )
    totals = np.cumsum(sizes, axis=0)
    launches = tuple(
        (kernel, int(ends[-1]), [table, wp.array(ends - 1, dtype=int, device=device)])
        for kernel, ends in zip(kernels, totals.T, strict=True)
        if ends[-1]
    )
    return CudaMechanicsBatch(
        launches,
        sum(g.cuda_dense_stages.term_count * len(g.layout.world_ids) for g in groups),
    )


def bind_cuda_trees(groups: list[_MechanicsBuffers]) -> CudaMechanicsBatch | None:
    """Batch tree work by boundary dimension and dependency depth.

    Args:
        groups: Staged recursive groups in global model order.

    Returns:
        Ordered launches for mixed layouts, or None for a single group.
    """
    if len(groups) < 2:
        return None
    device = groups[0].packed_params.device
    launches = []
    for planar in (False, True):
        selected = [
            g
            for g in groups
            if g.cuda_recursive_stages.elimination_config.is_planar == planar
        ]
        if not selected:
            continue
        dtype = (
            tree_batches.PlanarTreeGroup if planar else tree_batches.SpatialTreeGroup
        )
        rows = []
        stages = []
        counts = []
        for group in selected:
            stage = group.cuda_recursive_stages
            model = group.layout.model
            count = len(group.layout.world_ids)
            row = dtype()
            row.operands = group.packed_params
            row.num_dofs = model.num_generalized_velocities
            row.offset = (
                group.config_start
                + model.num_generalized_coordinates
                - model.num_generalized_velocities
            )
            row.motion = group.motion_workspace
            row.dynamics = group.dynamics_workspace
            row.valid = stage.valid
            row.fixed_sites = stage.fixed_sites
            row.prefixes = stage.prefixes
            row.nodes = stage.motion.nodes
            row.ranges = stage.motion.ranges
            row.blocks = stage.blocks.nodes
            row.block_ranges = stage.blocks.ranges
            row.motion_width = lanes_per_world(
                allocated_columns(group.motion_workspace).shape[2]
            )
            row.recovery_groups = stage.elimination_config.groups
            row.elimination_width = stage.elimination_config.launch_width(count)
            row.recovery_width = stage.elimination_config.recovery_width(count)
            row.sites = stage.projected_sites
            row.factors = group.factors
            row.result = group.result
            row.block_status = stage.block_status_codes
            row.status = group.status_codes
            rows.append(row)
            stages.append(stage)
            counts.append(count)
        table = wp.array(rows, dtype=dtype, device=device)

        def append(
            kernel: wp.Kernel,
            sizes: list[int],
            starts: list[int] | list[tuple[int, int]] | None = None,
            *,
            descriptors: wp.array = table,
        ) -> None:
            """Reserve only active ranges within one launch.

            Args:
                kernel: CUDA operation at this depth.
                sizes: Work per layout, zero for inactive groups.
                starts: First branch and optional count per layout for tree passes.
                descriptors: Bound workspaces for this boundary dimension.

            Returns:
                None. Adds a launch when at least one layout has work.
            """
            if not sum(sizes):
                return
            inputs = [
                descriptors,
                wp.array(np.cumsum(sizes) - 1, dtype=int, device=device),
            ]
            if starts is not None:
                inputs.append(wp.array(starts, dtype=int, device=device))
            launches.append((kernel, sum(sizes), inputs))

        append(
            tree_batches.increment_trees_cuda_kernel,
            [stage.valid.size for stage in stages],
        )
        append(
            tree_batches.evaluate_trees_columns_cuda_kernel,
            [
                row.motion.strain_columns.size * count
                if row.motion.strain_columns is not None
                else 0
                for row, count in zip(rows, counts, strict=True)
            ],
        )
        append(tree_batches.initialize_trees_cuda_kernel, counts)
        for depth in range(max(len(stage.motion.levels) for stage in stages)):
            levels = [
                s.motion.levels[depth] if depth < len(s.motion.levels) else (0, 0)
                for s in stages
            ]
            append(
                tree_batches.compose_trees_cuda_kernel,
                [
                    aligned_thread_count(n * size, row.motion_width)
                    for n, (_, size), row in zip(counts, levels, rows, strict=True)
                ],
                levels,
            )
        append(
            tree_batches.project_trees_cuda_kernel,
            [
                s.projected_sites.ranges.shape[0] * n
                if s.projected_sites.ranges is not None
                else 0
                for n, s in zip(counts, stages, strict=True)
            ],
        )
        append(
            tree_batches.project_tree_rows_cuda_kernel,
            [
                s.projected_sites.ranges.shape[0]
                * n
                * allocated_columns(r.motion).shape[2]
                if s.projected_sites.ranges is not None
                else 0
                for r, n, s in zip(rows, counts, stages, strict=True)
            ],
        )
        depths = range(max(len(stage.blocks.levels) for stage in stages))
        levels_by_depth = [
            [s.blocks.levels[i] if i < len(s.blocks.levels) else (0, 0) for s in stages]
            for i in depths
        ]
        for levels in reversed(levels_by_depth):
            for config in dict.fromkeys(s.elimination_config for s in stages):
                append(
                    PACKED_ELIMINATION_KERNELS[config],
                    [
                        config.launch_width(n) * size
                        if stage.elimination_config == config
                        else 0
                        for n, stage, (_, size) in zip(
                            counts, stages, levels, strict=True
                        )
                    ],
                    [first for first, _ in levels],
                )
        for levels in levels_by_depth[1:]:
            append(
                tree_batches.recover_trees_cuda_kernel,
                [
                    r.recovery_width * size
                    for r, (_, size) in zip(rows, levels, strict=True)
                ],
                [first for first, _ in levels],
            )
        append(tree_batches.finish_trees_cuda_kernel, counts)
    return CudaMechanicsBatch(tuple(launches), 0)
