"""Bind CUDA launches across compatible stages of different model layouts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import warp as wp

from ....mechanics import traversal
from ...math.spatial import Vec6d
from ...scheduling.cuda.ranges import (
    aligned_thread_count,
    lanes_per_world,
    layout_work_ranges,
)
from ..kernels.cuda import batches, independent_blocks, tree_batches
from ..kernels.cuda.block_elimination import has_packed_strides
from ..kernels.cuda.dense_solve import dense_threads_per_world
from ..mechanical_properties import MassProperties
from ..motion import motion_columns as allocated_columns

if TYPE_CHECKING:
    from ..workspace import _MechanicsBuffers


@dataclass(frozen=True)
class CudaMechanicsBatch:
    """Static CUDA launches shared by different model layouts.

    Attributes:
        launches: Kernel, work count and bound inputs for each stage.
        num_terms: Total requested entries over all dense worlds.
        owners: Host descriptors retaining indirect CUDA allocations.
    """

    launches: tuple[tuple[wp.Kernel, int, list], ...]
    num_terms: int
    owners: tuple = ()


def _bind_site_columns(
    row: batches.AssemblyGroup, motion: traversal.Traversal, device: wp.Device
) -> int:
    """Bind only columns on each mass site's ancestor path.

    Args:
        row: Packed assembly buffers.
        motion: Traversal with rigid site aggregates already applied.
        device: Owning CUDA device.

    Returns:
        Number of site and velocity pairs per world.
    """
    ranges, indices = traversal.active_velocity_dofs_by_node(motion)
    paths = ranges[motion.targets]
    if np.all(paths[:, 0] == row.num_dofs):
        return len(paths) * row.num_dofs
    pairs = []
    for site, (count, offset) in enumerate(paths):
        columns = range(count) if offset < 0 else indices[offset : offset + count]
        pairs.extend((site, column) for column in columns)
    row.site_columns = wp.array(
        np.asarray(pairs, dtype=np.int32).reshape(-1, 2), dtype=wp.vec2i, device=device
    )
    # Tiles straddling two branches and full force reductions also read
    # unreachable entries. These remain zero for the layout's lifetime.
    for array in (
        row.sites.loads,
        row.sites.columns,
        row.sites.moments,
        row.sites.planar_columns,
        row.sites.planar_inertia,
    ):
        if array is not None:
            array.zero_()
    return len(pairs)


def _bind_motion_group(buffers: _MechanicsBuffers) -> batches.MotionGroup:
    """Prepare sampled strain in the same order for single and mixed layouts.

    Args:
        buffers: Densely or recursively assembled mechanical layout.

    Returns:
        Motion and component tables with their device allocations.
    """
    stages = buffers.cuda_dense_stages or buffers.cuda_recursive_stages
    dynamics = buffers.dynamics_workspace
    assert stages is not None and dynamics is not None
    model = buffers.layout.model
    group = batches.MotionGroup()
    group.operands = buffers.packed_params
    group.configuration_offset = (
        buffers.config_start
        + model.num_generalized_coordinates
        - model.num_generalized_velocities
    )
    group.num_dofs = model.num_generalized_velocities
    group.motion = buffers.motion_workspace
    group.valid = stages.valid
    group.compute_rates = not dynamics.inertia_only and not dynamics.gravity_only
    group.compute_deviation = not dynamics.inertia_only and not dynamics.force_only
    group.dt = dynamics.dt
    if buffers.cuda_strain is None:
        _bind_strain_components(group, stages.traversal, buffers.packed_params.device)
    else:
        # A physical inertia response can reuse the forward solve's tables
        # with a descriptor that requests only the two strain samples.
        source = buffers.cuda_strain.owners[0]
        group.component_slots = source.component_slots
        group.strain_column_indices = source.strain_column_indices
        group.strain_column_ranges = source.strain_column_ranges
        group.contractions = source.contractions
    return group


def bind_strain_evaluation(buffers: _MechanicsBuffers) -> CudaMechanicsBatch | None:
    """Bind the component pass before direct increment and mass kernels.

    Args:
        buffers: Stable operands and sampled traversal of one layout.

    Returns:
        Launch with retained tables, or None for an unsampled traversal.
    """
    group = _bind_motion_group(buffers)
    if group.component_slots is None:
        return None
    basis = buffers.motion_workspace.strain_basis
    basis.component_slots = group.component_slots
    basis.contractions = group.contractions
    device = buffers.packed_params.device
    device_motion_groups = wp.array([group], dtype=batches.MotionGroup, device=device)
    count = group.strain_column_ranges.size * group.operands.shape[0]
    launches = _stage_launches(
        device_motion_groups,
        (batches.contract_strain_components_cuda_kernel,),
        [(count,)],
    )
    return CudaMechanicsBatch(launches, 0, (group,))


def _stage_launches(
    table: wp.array, kernels: tuple[wp.Kernel, ...], sizes: list[tuple[int, ...]]
) -> tuple[tuple[wp.Kernel, int, list], ...]:
    """Bind the active stages of a motion or assembly batch.

    Args:
        table: Device descriptors in layout order.
        kernels: One kernel per stage in execution order.
        sizes: One tuple per layout with a thread count for each stage.

    Returns:
        Kernel, total thread count and arguments for each nonempty stage.
    """
    launches = []
    for kernel, counts in zip(kernels, zip(*sizes, strict=True), strict=True):
        if bounds := layout_work_ranges(counts, table.device):
            total, ends = bounds
            launches.append((kernel, total, [table, ends]))
    return tuple(launches)


def _motion_launches(
    motion_groups: list[batches.MotionGroup], device_motion_groups: wp.array
) -> tuple[tuple[wp.Kernel, int, list], ...]:
    """Pack local motion across all layouts, including different boundary dimensions.

    Args:
        motion_groups: Local motion descriptors in execution order.
        device_motion_groups: Device copy in the same order, shared with column propagation.

    Returns:
        Contractions, increments and active strain columns with empty stages omitted.
    """
    sizes = []
    for group in motion_groups:
        count = group.operands.shape[0]
        columns = group.motion.strain_columns
        sizes.append(
            (
                group.strain_column_ranges.size * count
                if group.strain_column_ranges is not None
                else 0,
                group.valid.size,
                columns.size * count if columns is not None else 0,
            )
        )
    kernels = (
        batches.contract_strain_components_cuda_kernel,
        batches.evaluate_increments_groups_cuda_kernel,
        batches.evaluate_groups_columns_cuda_kernel,
    )
    return _stage_launches(device_motion_groups, kernels, sizes)


def _bind_strain_components(
    row: batches.MotionGroup, motion: traversal.Traversal, device: wp.Device
) -> None:
    """Share sampled strain evaluation across dense and recursive schedules.

    Args:
        row: Motion descriptor shared with dense or tree execution.
        motion: Traversal in the same order as the device samples.
        device: Device owning all coefficient tables.

    Returns:
        None. Allocate storage only for components with contributing modes.
    """
    sampled = np.flatnonzero(motion.steps[:, traversal.SAMPLE_START] >= 0)
    if not sampled.size:
        return
    components = np.asarray(motion.strain_basis.components)
    slots = np.full((len(motion.steps), 6), -1, dtype=np.int32)
    ranges = []
    columns = []
    for node in sampled:
        first, stop = motion.steps[node, [traversal.START, traversal.STOP]].astype(int)
        for component in range(6):
            indices = np.flatnonzero(components[first:stop] == component)
            if indices.size:
                slots[node, component] = len(ranges)
                begin = len(columns)
                columns.extend(first + indices)
                ranges.append((node, component, begin, len(columns)))
    if not ranges:
        return
    row.component_slots = wp.array(slots, dtype=int, device=device)
    row.strain_column_indices = wp.array(columns, dtype=int, device=device)
    row.strain_column_ranges = wp.array(ranges, dtype=wp.vec4i, device=device)
    num_values = 5 if row.compute_deviation else 4 if row.compute_rates else 2
    row.contractions = wp.empty(
        (len(ranges), num_values, row.operands.shape[0]),
        dtype=wp.float64,
        device=device,
    )


def bind_cuda_assembly(
    groups: list[_MechanicsBuffers], solve: bool, terms_dtype: str | None = None
) -> CudaMechanicsBatch | None:
    """Bind dense work by stage, keeping cooperative systems warp aligned.

    Args:
        groups: Dense CUDA workspaces in runtime order.
        solve: Factor the inertia for forward dynamics.
        terms_dtype: Public precision when exporting all terms.

    Returns:
        Prebound launches, or None for an independent layout.
    """
    if len(groups) < 2:
        return None
    device = groups[0].packed_params.device
    descriptors = []
    motion_groups = []
    sizes = []
    for group in sorted(
        groups,
        key=lambda g: (
            g.motion_workspace.planar_poses is None,
            g.motion_workspace.steps.shape[0],
            g.layout.model.num_generalized_velocities,
        ),
    ):
        model = group.layout.model
        stages = group.cuda_dense_stages
        assert stages is not None
        row = batches.AssemblyGroup()
        row.operands = group.packed_params
        row.num_dofs = model.num_generalized_velocities
        row.configuration_offset = (
            group.config_start + model.num_generalized_coordinates - row.num_dofs
        )
        row.motion = group.motion_workspace
        row.dynamics = group.dynamics_workspace
        if terms_dtype is not None:
            stages.sites.validation_codes = group.status_codes
            stages.sites.single_precision = terms_dtype == "float32"
        row.sites = stages.sites
        row.valid = stages.valid
        row.status = group.status_codes
        row.result = group.result
        width = dense_threads_per_world(model.num_generalized_velocities)
        row.lanes = width
        count = len(group.layout.world_ids)
        shape = (row.sites.loads.shape[0], count)
        row.bodies = wp.empty(shape, dtype=MassProperties, device=device)
        row.stress = wp.empty(shape, dtype=Vec6d, device=device)
        row.weights = wp.empty(shape, dtype=wp.float64, device=device)
        motion = stages.traversal
        site_columns = _bind_site_columns(row, motion, device)
        motion_group = _bind_motion_group(group)
        row.component_slots = motion_group.component_slots
        row.contractions = motion_group.contractions
        motion_groups.append(motion_group)
        descriptors.append(row)
        sizes.append(
            (
                count,
                model.num_generalized_velocities * count,
                row.motion.terminal_nodes.size * (row.num_dofs + 1) * count
                if row.motion.terminal_nodes is not None
                else 0,
                stages.sites.loads.shape[0] * count,
                site_columns * count,
                stages.assembly_size * count,
                aligned_thread_count(count, width) if solve else 0,
            )
        )
    table = wp.array(descriptors, dtype=batches.AssemblyGroup, device=device)
    kernels = (
        batches.compose_poses_groups_cuda_kernel,
        batches.compose_columns_groups_cuda_kernel,
        batches.compose_terminal_groups_cuda_kernel,
        batches.project_groups_cuda_kernel,
        batches.project_columns_groups_cuda_kernel,
        batches.assemble_groups_cuda_kernel,
        batches.solve_dense_groups_cuda_kernel,
    )
    device_motion_groups = wp.array(
        motion_groups, dtype=batches.MotionGroup, device=device
    )
    launches = _stage_launches(table, kernels, sizes)
    return CudaMechanicsBatch(
        _motion_launches(motion_groups, device_motion_groups) + launches,
        sum(g.cuda_dense_stages.term_count * len(g.layout.world_ids) for g in groups),
        (*descriptors, *motion_groups),
    )


def bind_independent_blocks(
    group: _MechanicsBuffers,
) -> tuple[independent_blocks.IndependentBlocks, tuple[int, int]]:
    """Bind parentless block projections and their retained factors.

    Args:
        group: One recursive workspace, including any shared projection.

    Returns:
        Device descriptor and the assembly and factorization launch sizes.
    """
    stages = group.cuda_recursive_stages
    sites = stages.projected_sites
    model = group.layout.model
    worlds = len(group.layout.world_ids)
    row = independent_blocks.IndependentBlocks()
    row.operands = group.packed_params
    row.load_offset = (
        group.config_start
        + model.num_generalized_coordinates
        + model.num_generalized_velocities
    )
    row.dynamics = group.dynamics_workspace
    row.entries = stages.independent_entries
    row.blocks = group.factors.elimination_blocks
    row.sources = group.factors.block_sources
    row.ranges = sites.ranges
    row.triangles = sites.inertia_triangle
    row.efforts = sites.effort
    row.passive = sites.passive_force
    row.factors = group.factors.local_ldl_factors
    row.result = group.result
    row.block_status = stages.block_status_codes
    row.status = group.status_codes
    row.panels = stages.panels
    row.panel_ends = stages.panel_ends
    return row, (
        row.entries.size * worlds,
        stages.panel_threads,
    )


# Each stage consumes the preceding stage's complete output.
_TREE_PROJECTION_STAGES = (
    (
        tree_batches.initialize_trees_cuda_kernel,
        tree_batches.initialize_mixed_trees_cuda_kernel,
    ),
    (
        tree_batches.compose_trees_cuda_kernel,
        tree_batches.compose_mixed_trees_cuda_kernel,
    ),
    (
        tree_batches.project_trees_cuda_kernel,
        tree_batches.project_mixed_trees_cuda_kernel,
    ),
    (
        tree_batches.project_tree_columns_cuda_kernel,
        tree_batches.project_mixed_tree_columns_cuda_kernel,
    ),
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
    owners = []
    motion_groups = []
    column_counts = []
    finishes = []
    # Each projection stage may have work in only one boundary dimension.
    projection: dict[wp.Kernel, dict[int, dict[int, tuple[int, list]]]] = {
        kernel: {} for kernel, _ in _TREE_PROJECTION_STAGES
    }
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
            row.configuration_offset = (
                group.config_start
                + model.num_generalized_coordinates
                - model.num_generalized_velocities
            )
            row.motion = group.motion_workspace
            row.dynamics = group.dynamics_workspace
            row.valid = stage.valid
            row.fixed_sites = stage.fixed_sites
            row.parallel_motion_columns = stage.parallel_motion_columns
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
            motion_group = _bind_motion_group(group)
            row.component_slots = motion_group.component_slots
            row.contractions = motion_group.contractions
            motion_groups.append(motion_group)
            motion_group.has_fixed_transforms = stage.has_fixed_transforms
            column_counts.append(
                (count * row.num_dofs if stage.parallel_motion_columns else 0,)
            )
            rows.append(row)
            stages.append(stage)
            counts.append(count)
        owners.extend(rows)
        table = wp.array(rows, dtype=dtype, device=device)

        def append(
            kernel: wp.Kernel,
            sizes: list[int],
            starts: list[int] | list[tuple[int, int]] | None = None,
            *,
            descriptors: wp.array = table,
            boundary_width: int = 3 if planar else 6,
            depth: int = 0,
        ) -> None:
            """Reserve only active ranges within one launch.

            Args:
                kernel: CUDA operation at this depth.
                sizes: Work per layout, zero for inactive groups.
                starts: First branch and optional count per layout for tree passes.
                descriptors: Bound workspaces for this boundary dimension.
                boundary_width: Three planar or six spatial components.
                depth: Composition level for matching unlike trees.

            Returns:
                None. Adds a launch when at least one layout has work.
            """
            bounds = layout_work_ranges(sizes, device)
            if bounds is None:
                return
            total, ends = bounds
            inputs = [descriptors, ends]
            if starts is not None:
                inputs.append(wp.array(starts, dtype=int, device=device))
            if kernel in projection:
                projection[kernel].setdefault(depth, {})[boundary_width] = total, inputs
            else:
                launches.append((kernel, total, inputs))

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
                depth=depth,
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
            tree_batches.project_tree_columns_cuda_kernel,
            [
                s.projected_sites.active_columns.size * n
                if s.projected_sites.active_columns is not None
                else 0
                for n, s in zip(counts, stages, strict=True)
            ],
        )
        depths = range(max(len(stage.blocks.levels) for stage in stages))
        levels_by_depth = [
            [s.blocks.levels[i] if i < len(s.blocks.levels) else (0, 0) for s in stages]
            for i in depths
        ]
        # Check strides once per layout. An isolated sibling can widen the
        # factor arrays but never contributes to the connected branch solve.
        by_config = {}
        for index, stage in enumerate(stages):
            if stage.blocks.levels:
                by_config.setdefault(stage.elimination_config, []).append(index)
        packed = {
            i: has_packed_strides(rows[i])
            for config, indices in by_config.items()
            if config.threads_per_group > 1
            for i in indices
        }
        for depth in reversed(depths):
            levels = levels_by_depth[depth]
            for config, indices in by_config.items():
                active = [i for i in indices if levels[i][1]]
                if not active:
                    continue
                width = max(stages[i].blocks.max_block_widths[depth] for i in active)
                kernel = tree_batches.elimination_kernel(
                    config, width, packed=all(packed.get(i, False) for i in active)
                )
                sizes = [0] * len(stages)
                for i in active:
                    sizes[i] = rows[i].elimination_width * levels[i][1]
                append(kernel, sizes, [first for first, _ in levels])
        for levels in levels_by_depth[1:]:
            append(
                tree_batches.recover_trees_cuda_kernel,
                [
                    r.recovery_width * size
                    for r, (_, size) in zip(rows, levels, strict=True)
                ],
                [first for first, _ in levels],
            )
        finishes.append(
            (
                table,
                [
                    (0 if stage.sole_independent_block else n,)
                    for stage, n in zip(stages, counts, strict=True)
                ],
            )
        )
    device_motion_groups = wp.array(
        motion_groups, dtype=batches.MotionGroup, device=device
    )
    projection_launches = []
    for kernel, mixed in _TREE_PROJECTION_STAGES:
        if kernel is tree_batches.compose_trees_cuda_kernel:
            # Only layouts initialized with complete poses propagate columns here.
            projection_launches.extend(
                _stage_launches(
                    device_motion_groups,
                    (batches.compose_group_columns_cuda_kernel,),
                    column_counts,
                )
            )
        for depth in sorted(projection[kernel]):
            boundaries = projection[kernel][depth]
            if len(boundaries) == 1:
                total, inputs = next(iter(boundaries.values()))
                projection_launches.append((kernel, total, inputs))
            else:
                count, spatial = boundaries[6]
                size, planar_inputs = boundaries[3]
                start = aligned_thread_count(count, 1)
                projection_launches.append(
                    (mixed, start + size, [count, start, *spatial, *planar_inputs])
                )
    launches[:0] = projection_launches
    direct = [
        bind_independent_blocks(g)
        for g in groups
        if g.cuda_recursive_stages.independent_entries is not None
    ]
    if direct:
        descriptors, sizes = zip(*direct, strict=True)
        owners.extend(descriptors)
        packed = wp.array(
            list(descriptors), dtype=independent_blocks.IndependentBlocks, device=device
        )
        launches.extend(
            _stage_launches(
                packed,
                (
                    independent_blocks.assemble_independent_groups_cuda_kernel,
                    independent_blocks.solve_kernel(
                        max(row.factors.shape[2] for row in descriptors), packed=True
                    ),
                ),
                list(sizes),
            )
        )
    for table, counts in finishes:
        launches.extend(
            _stage_launches(table, (tree_batches.finish_trees_cuda_kernel,), counts)
        )
    return CudaMechanicsBatch(
        _motion_launches(motion_groups, device_motion_groups) + tuple(launches),
        0,
        (*owners, *motion_groups),
    )
