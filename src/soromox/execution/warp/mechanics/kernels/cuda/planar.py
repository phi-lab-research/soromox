# ruff: noqa: UP018
"""Compute planar leaf motion in the thread projecting its mass."""

from typing import Any

import warp as wp

from .....mechanics import traversal
from .....status import StatusCode
from ...assembly import DynamicsWorkspace
from ...kinematics import eval_planar_increment
from ...links import eval_link_motion
from ...mechanical_properties import update_cached_params
from ...motion import MotionWorkspace
from ..operands import pack_operand_block
from .motion import initialize_cuda_motion
from .projection import CudaSiteContributions, project_site

wp.set_module_options({"enable_backward": False})
_INVALID_INPUT = wp.constant(int(StatusCode.INVALID_INPUT))


@wp.func
def _propagate_planar_node(
    packed_params: wp.array2d[wp.float64],
    configuration_offset: int,
    num_dofs: int,
    motion: MotionWorkspace,
    world: int,
    node: int,
) -> bool:
    """Advance directly from the root to one planar mass site.

    Args:
        packed_params: Physical fields, configuration and velocity.
        configuration_offset: First configuration column.
        num_dofs: Width of the velocity vector.
        motion: Parent poses and their velocity columns.
        world: Row in this layout.
        node: Destination in the backbone traversal.

    Returns:
        Whether strain and rotation are valid.
    """
    samples, left_rate, right_rate, valid = eval_link_motion(
        motion.steps,
        motion.strain_basis,
        packed_params,
        world,
        node,
        configuration_offset,
        motion.reference_abscissas[world, node],
        configuration_offset + num_dofs,
        True,
    )
    return (
        eval_planar_increment(
            motion,
            packed_params,
            world,
            node,
            int(motion.steps[node, traversal.PARENT]),
            num_dofs,
            samples,
            left_rate,
            right_rate,
            True,
            True,
            False,
            False,
        )
        and valid
    )


@wp.func_native("""
#ifdef __CUDA_ARCH__
__syncwarp();
#endif
""")
def _sync_inputs() -> None:
    """Publish all packed input fields before reading them.

    Returns:
        None. The entire hardware warp participates.
    """
    ...


@wp.kernel
def pack_planar_inputs_cuda_kernel(
    world_ids: wp.array[int],
    fields: wp.array[Any],
    q: wp.array2d[Any],
    v: wp.array2d[Any],
    configuration_offset: int,
    motion: MotionWorkspace,
    dynamics: DynamicsWorkspace,
    dof_indices: wp.array[int],
    increment_validity: wp.array2d[int],
    packed_params: wp.array2d[wp.float64],
    status_codes: wp.array[int],
) -> None:
    """Pack and validate a planar query before independent site projection.

    Args:
        world_ids: Runtime world indices for this layout.
        fields: Bound physical fields.
        q: Generalized coordinates.
        v: Generalized velocities.
        configuration_offset: First configuration column.
        motion: Root pose and velocity columns.
        dynamics: Material and passive force buffers.
        dof_indices: Optional column selection for the common gather operation.
        increment_validity: Empty for sites that validate motion during projection.
        packed_params: Packed fields for the mass site workers.
        status_codes: Per world diagnostics.

    Returns:
        None. Refresh root motion, physical properties and validity.
    """
    thread = wp.tid()
    world = thread // 32
    lane = thread % 32
    num_dofs = v.shape[1]
    for index in range(lane, fields.shape[0] + 3, 32):
        pack_operand_block(
            world,
            index,
            world_ids,
            fields,
            q,
            v,
            v,
            False,
            True,
            configuration_offset,
            dof_indices,
            num_dofs,
            packed_params,
        )
    _sync_inputs()
    if lane == 0:
        valid = initialize_cuda_motion(
            packed_params,
            configuration_offset,
            num_dofs,
            motion,
            dynamics,
            increment_validity,
            world,
        )
        update_cached_params(dynamics, packed_params, world)
        status_codes[world] = wp.where(valid, 0, _INVALID_INPUT)


@wp.kernel
def project_planar_leaves_cuda_kernel(
    packed_params: wp.array2d[wp.float64],
    configuration_offset: int,
    num_dofs: int,
    motion: MotionWorkspace,
    dynamics: DynamicsWorkspace,
    sites: CudaSiteContributions,
) -> None:
    """Compute a terminal motion and its inertia and force contributions.

    Args:
        packed_params: Physical inputs and state for each world.
        configuration_offset: First configuration column.
        num_dofs: Number of velocity columns.
        motion: Planar motion buffers with completed parent nodes.
        dynamics: Material and mass descriptors.
        sites: Private columns and loads for the shared assembly kernel.

    Returns:
        None. Flag invalid motion through the mass validation field.
    """
    site, world = wp.tid()
    valid = _propagate_planar_node(
        packed_params,
        configuration_offset,
        num_dofs,
        motion,
        world,
        motion.targets[site],
    )
    project_site(
        site,
        world,
        packed_params,
        configuration_offset,
        num_dofs,
        motion,
        dynamics,
        sites,
    )
    if not valid:
        sites.loads[site, world, sites.loads.shape[2] - 1] = wp.float64(-1.0)
