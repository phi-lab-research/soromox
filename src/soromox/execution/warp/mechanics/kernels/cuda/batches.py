"""Project and reduce mass samples across models with different dimensions."""

import warp as wp

from ...assembly import DynamicsWorkspace
from ...motion import MotionWorkspace
from .assembly import assemble_term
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
    """

    operands: wp.array2d[wp.float64]
    offset: int
    num_dofs: int
    motion: MotionWorkspace
    dynamics: DynamicsWorkspace
    sites: CudaSiteContributions


@wp.func
def locate_work(ends: wp.array[int], index: int) -> tuple[int, int]:
    """Resolve a flat work index without padding models to the largest layout.

    Args:
        ends: Inclusive final thread index per model.
        index: Global thread index.

    Returns:
        Model index and local thread index.
    """
    group = wp.lower_bound(ends, index)
    local = index
    if group > 0:
        local -= ends[group - 1] + 1
    return group, local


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
    assemble_term(
        local // count,
        local % count,
        group.num_dofs,
        group.sites,
        group.dynamics,
    )
