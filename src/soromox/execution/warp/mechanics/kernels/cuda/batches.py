"""Project and reduce mass samples across models with different dimensions."""

import warp as wp

from ....scheduling.cuda.ranges import locate_work
from ...assembly import DynamicsWorkspace
from ...motion import MotionWorkspace
from .assembly import assemble_tile_or_force
from .dense import factor_dense_cuda
from .motion import (
    compose_motion_column_cuda,
    compose_motion_cuda,
    compose_terminal_motion_cuda,
    evaluate_increment_cuda,
    evaluate_strain_column_cuda,
)
from .projection import CudaSiteContributions, project_site

wp.set_module_options({"enable_backward": False})


@wp.struct
class AssemblyGroup:
    """Device views for one model in a packed launch.

    Attributes:
        operands: Parameters and state owned by the group's workspace.
        offset: Velocity aligned configuration offset.
        num_dofs: Generalized velocity width for this model.
        motion: Composed frames and velocity columns.
        dynamics: Physical descriptors and term buffers.
        sites: Independent projection destinations.
        valid: Validity per motion increment.
        status: Diagnostic codes per world.
        result: Output terms or accelerations.
        lanes: Cooperative solve width per world.
    """

    operands: wp.array2d[wp.float64]
    offset: int
    num_dofs: int
    motion: MotionWorkspace
    dynamics: DynamicsWorkspace
    sites: CudaSiteContributions
    valid: wp.array2d[int]
    status: wp.array[int]
    result: wp.array2d[wp.float64]
    lanes: int


@wp.kernel
def project_groups_cuda_kernel(
    groups: wp.array[AssemblyGroup], ends: wp.array[int]
) -> None:
    """Project one mass sample per thread across all selected models.

    Args:
        groups: Device descriptors in model order.
        ends: Inclusive last projection index per model.

    Returns:
        None. Write each contribution in its owning model's workspace.
    """
    index, local = locate_work(ends, wp.tid())
    group = groups[index]
    count = group.operands.shape[0]
    project_site(
        local // count,
        local % count,
        group.operands,
        group.offset,
        group.num_dofs,
        group.motion,
        group.dynamics,
        group.sites,
    )


@wp.kernel
def assemble_groups_cuda_kernel(
    groups: wp.array[AssemblyGroup], ends: wp.array[int]
) -> None:
    """Reduce independent entries in each model's original site order.

    Args:
        groups: Device descriptors in model order.
        ends: Inclusive last reduction index per model.

    Returns:
        None. Write the requested columns in each model's term buffer.
    """
    index, local = locate_work(ends, wp.tid())
    group = groups[index]
    count = group.operands.shape[0]
    assemble_tile_or_force(
        local // count,
        local % count,
        group.num_dofs,
        group.sites,
        group.dynamics,
    )


@wp.kernel
def evaluate_increments_groups_cuda_kernel(
    groups: wp.array[AssemblyGroup], ends: wp.array[int]
) -> None:
    """Evaluate local poses and rates across layouts.

    Args:
        groups: Device workspaces in layout order.
        ends: Inclusive final thread index per layout.

    Returns:
        None. Write results in local world order.
    """
    index, local = locate_work(ends, wp.tid())
    group = groups[index]
    count = group.operands.shape[0]
    evaluate_increment_cuda(
        local // count,
        local % count,
        group.operands,
        group.offset,
        group.num_dofs,
        group.motion,
        not group.dynamics.inertia_only and not group.dynamics.gravity_only,
        group.valid,
    )


@wp.kernel
def compose_poses_groups_cuda_kernel(
    groups: wp.array[AssemblyGroup], ends: wp.array[int]
) -> None:
    """Compose one world per thread across layouts.

    Args:
        groups: Device workspaces in layout order.
        ends: Inclusive final thread index per layout.

    Returns:
        None. Write results in local world order.
    """
    index, local = locate_work(ends, wp.tid())
    group = groups[index]
    compose_motion_cuda(
        local,
        group.operands,
        group.offset,
        group.num_dofs,
        group.motion,
        group.dynamics,
        group.valid,
        group.status,
    )


@wp.kernel
def compose_columns_groups_cuda_kernel(
    groups: wp.array[AssemblyGroup], ends: wp.array[int]
) -> None:
    """Transport one velocity column per thread across layouts.

    Args:
        groups: Device workspaces in layout order.
        ends: Inclusive final thread index per layout.

    Returns:
        None. Write results in local world order.
    """
    index, local = locate_work(ends, wp.tid())
    group = groups[index]
    compose_motion_column_cuda(
        local // group.num_dofs, local % group.num_dofs, group.motion
    )


@wp.kernel
def compose_terminal_groups_cuda_kernel(
    groups: wp.array[AssemblyGroup], ends: wp.array[int]
) -> None:
    """Compose independent terminal motion across dense layouts.

    Args:
        groups: Device descriptors in layout order.
        ends: Inclusive final work item per layout.

    Returns:
        None. Finish every childless motion before projection.
    """
    index, local = locate_work(ends, wp.tid())
    group = groups[index]
    count = group.valid.shape[1]
    component = local // count
    compose_terminal_motion_cuda(
        group.motion,
        local % count,
        component // (group.num_dofs + 1),
        component % (group.num_dofs + 1),
        not group.dynamics.inertia_only and not group.dynamics.gravity_only,
    )


@wp.kernel
def solve_dense_groups_cuda_kernel(
    groups: wp.array[AssemblyGroup], ends: wp.array[int]
) -> None:
    """Factor local systems within aligned cooperative groups.

    Args:
        groups: Device workspaces in layout order.
        ends: Inclusive final thread index per layout.

    Returns:
        None. Write results in local world order.
    """
    index, local = locate_work(ends, wp.tid())
    group = groups[index]
    world = local // group.lanes
    if world < group.operands.shape[0]:
        factor_dense_cuda(
            world,
            group.operands,
            group.offset,
            group.num_dofs,
            group.lanes,
            group.dynamics.terms,
            group.dynamics.inertia_only,
            group.sites.loads,
            group.result,
            group.status,
        )


@wp.kernel(enable_backward=False, module="unique")
def evaluate_groups_columns_cuda_kernel(
    rows: wp.array[AssemblyGroup], ends: wp.array[int]
) -> None:
    """Evaluate variable strain directions across packed groups.

    Args:
        rows: Packed layouts.
        ends: Inclusive final worker per layout.

    Returns:
        None. Write one local column per worker.
    """
    index, local = locate_work(ends, wp.tid())
    row = rows[index]
    count = row.operands.shape[0]
    evaluate_strain_column_cuda(row.motion, row.operands, local // count, local % count)
