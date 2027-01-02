"""Assemble and solve independent recursive blocks without parent transport."""

import warp as wp

from ....scheduling.cuda.ranges import locate_work
from ...assembly import DynamicsWorkspace, has_coordinate_terms
from .assembly import material_inertia_entry
from .panel_factorization import PANEL_FACTORIZATION_SOURCE
from .projection import resolve_cuda_site_index

wp.set_module_options({"enable_backward": False})


@wp.struct
class IndependentBlocks:
    """Bind every independent coordinate block of one model layout.

    Attributes:
        operands: Physical fields, state and applied loads.
        load_offset: First applied force in the operand row.
        dynamics: Masses, material and coordinate impedance.
        entries: Block, local row and column, with -1 for the load column.
        blocks: Recursive coordinate and source ranges.
        sources: Sites contributing to each block in reduction order.
        ranges: Packed site contribution offsets.
        triangles: Site inertia triangles.
        efforts: Gravity and bias contributions.
        passive: Material forces.
        factors: Assembled triangles overwritten by unscaled reverse LDL factors.
        result: Applied loads overwritten by accelerations.
        block_status: Status per block and world.
        status: Input validation and final world diagnostics.
        panels: Block and lane count for each independent component.
        panel_ends: Inclusive thread bounds of the panel ranges.
    """

    operands: wp.array2d[wp.float64]
    load_offset: int
    dynamics: DynamicsWorkspace
    entries: wp.array[wp.vec3i]
    blocks: wp.array2d[int]
    sources: wp.array2d[int]
    ranges: wp.array[wp.vec4i]
    triangles: wp.array2d[wp.float64]
    efforts: wp.array2d[wp.float64]
    passive: wp.array2d[wp.float64]
    factors: wp.array3d[wp.float64]
    result: wp.array2d[wp.float64]
    block_status: wp.array2d[int]
    status: wp.array[int]
    panels: wp.array[wp.vec2i]
    panel_ends: wp.array[int]


@wp.func
def _assemble_entry(group: IndependentBlocks, index: int) -> None:
    """Sum a local matrix or load entry in site order.

    Args:
        group: Shared recursive buffers for one model.
        index: Entry and world in the flattened launch.

    Returns:
        None. Write one initial value for the panel solve.
    """
    worlds = group.result.shape[0]
    world = index % worlds
    task = group.entries[index // worlds]
    block = task[0]
    row = task[1]
    column = task[2]
    start = group.blocks[block, 0]
    dof = start + row
    num_dofs = group.result.shape[1]
    dynamics = group.dynamics
    begin = group.blocks[block, 4]
    end = group.blocks[block, 5]
    if column < 0:
        if dynamics.inertia_only:
            return
        load = group.operands[world, group.load_offset + dof]
        if has_coordinate_terms(dynamics):
            load -= dynamics.terms[world, dof]
        for item in range(begin, end):
            site = group.sources[item, 1]
            physical = resolve_cuda_site_index(dynamics, site)
            strain = dynamics.site_stiffness_ranges[physical]
            offset = group.ranges[site][2]
            if dof >= strain[0] and dof < strain[1]:
                load -= group.passive[offset + dof - strain[0], world]
            load += group.efforts[offset + row, world]
        group.result[world, dof] = load
        return
    inertia = wp.float64(0.0)
    if has_coordinate_terms(dynamics):
        if row == column:
            inertia = dynamics.terms[world, num_dofs + dof]
        if not dynamics.inertia_only and dynamics.dt > wp.float64(0.0):
            slot = 2 * num_dofs + dof * dynamics.max_block_dofs
            inertia += dynamics.terms[world, slot + row - column]
    inertia += material_inertia_entry(dynamics, world, dof, start + column)
    entry = row * (row + 1) // 2 + column
    for item in range(begin, end):
        site = group.sources[item, 1]
        inertia += group.triangles[group.ranges[site][3] + entry, world]
    group.factors[world, dof, column] = inertia


@wp.kernel
def assemble_independent_cuda_kernel(group: IndependentBlocks) -> None:
    """Assemble an independent layout.

    Args:
        group: Model buffers.

    Returns:
        None. Populate the triangles and loads.
    """
    _assemble_entry(group, wp.tid())


@wp.kernel
def assemble_independent_groups_cuda_kernel(
    groups: wp.array[IndependentBlocks], ends: wp.array[int]
) -> None:
    """Assemble local triangles and loads across packed layouts.

    Args:
        groups: Model descriptors.
        ends: Inclusive thread bounds.

    Returns:
        None. Write one entry per worker.
    """
    layout, index = locate_work(ends, wp.tid())
    _assemble_entry(groups[layout], index)


def _make_solve_kernels(rows_per_lane: int) -> tuple[wp.Kernel, wp.Kernel]:
    """Size a shared panel for one hardware warp.

    Args:
        rows_per_lane: One when the block fits a warp, two for wider panels.

    Returns:
        Kernels for a single layout and for packed layouts.
    """

    @wp.func_native(
        f"#define SOROMOX_INDEPENDENT_BLOCK\nconstexpr int rows_per_lane = {rows_per_lane};\n"
        + PANEL_FACTORIZATION_SOURCE
    )
    def _factor_block_cuda(
        world: int,
        block: int,
        threads_per_world: int,
        blocks: wp.array2d[int],
        sources: wp.array2d[int],
        dynamics: DynamicsWorkspace,
        factors: wp.array3d[wp.float64],
        result: wp.array2d[wp.float64],
        block_status: wp.array2d[int],
        status_codes: wp.array[int],
    ) -> None:
        """Factor a local system from the last pivot to the first.

        Args:
            world: Local world index.
            block: Independent coordinate block.
            threads_per_world: Lanes cooperating on the block.
            blocks: Coordinate ranges and source bounds.
            sources: Physical site references for validation.
            dynamics: Mass validity and inertia response mode.
            factors: Local triangle and destination for the recursive factors.
            result: Generalized load and acceleration storage.
            block_status: Per-block diagnostics.
            status_codes: World status for a single independent block.

        Returns:
            None. Preserve the factors for additional response loads.
        """
        ...

    @wp.func(module="unique")
    def _solve_block(group: IndependentBlocks, index: int) -> None:
        """Assign one cooperating group to each block and world.

        Args:
            group: Model storage with assembled triangles and loads.
            index: Thread index relative to the layout.

        Returns:
            None. Record each block's diagnostics separately.
        """
        panel, local = locate_work(group.panel_ends, index)
        descriptor = group.panels[panel]
        world = local // descriptor[1]
        if world < group.result.shape[0]:
            _factor_block_cuda(
                world,
                descriptor[0],
                descriptor[1],
                group.blocks,
                group.sources,
                group.dynamics,
                group.factors,
                group.result,
                group.block_status,
                group.status,
            )

    @wp.kernel(enable_backward=False, module="unique")
    def solve_independent_cuda_kernel(group: IndependentBlocks) -> None:
        """Solve the blocks in one layout.

        Args:
            group: Model buffers.

        Returns:
            None. Write factors, accelerations and status.
        """
        _solve_block(group, wp.tid())

    @wp.kernel(enable_backward=False, module="unique")
    def solve_independent_groups_cuda_kernel(
        groups: wp.array[IndependentBlocks], ends: wp.array[int]
    ) -> None:
        """Solve independent blocks across packed layouts.

        Args:
            groups: Model descriptors.
            ends: Inclusive thread bounds aligned to CUDA warps.

        Returns:
            None. Write factors, accelerations and status.
        """
        layout, index = locate_work(ends, wp.tid())
        _solve_block(groups[layout], index)

    return solve_independent_cuda_kernel, solve_independent_groups_cuda_kernel


_SINGLE_ROW = _make_solve_kernels(1)
_DOUBLE_ROW = _make_solve_kernels(2)


def solve_kernel(max_block_width: int, *, packed: bool) -> wp.Kernel:
    """Reserve a second row only if a coordinate block spans a CUDA warp.

    Args:
        max_block_width: Maximum local factor width across the launch.
        packed: Use the descriptor table for multiple layouts.

    Returns:
        The same panel algorithm compiled with sufficient shared rows.
    """
    single, multiple = _DOUBLE_ROW if max_block_width > 32 else _SINGLE_ROW
    return multiple if packed else single
