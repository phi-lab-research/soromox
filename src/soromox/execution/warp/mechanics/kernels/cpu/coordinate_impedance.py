# ruff: noqa: UP018
"""Warp CPU kernels for coordinate impedance."""

from typing import Any

import warp as wp

from ...assembly import DynamicsWorkspace
from ...coordinate_impedance import (
    CoordinateImpedanceWorkspace,
    _solve_impedance_efforts,
)
from ...motion import MotionWorkspace, block_columns
from ...recursive import (
    solve_recursive_dynamics,
)

wp.set_module_options({"enable_backward": False})


@wp.kernel(module="unique", enable_backward=False)
def forward_dynamics_with_impedance_cpu_kernel(
    first_world: int,
    packed_params: wp.array2d[wp.float64],
    configuration_offset: int,
    num_dofs: int,
    motion_workspace: MotionWorkspace,
    dynamics_workspace: DynamicsWorkspace,
    factors: Any,
    impedance_workspace: CoordinateImpedanceWorkspace,
    result: wp.array2d[wp.float64],
    status_codes: wp.array[int],
) -> None:
    """Solve the tree and its coordinate impedance in one CPU worker dispatch.

    Args:
        first_world: First packed row assigned to this launch.
        packed_params: Packed fields, configuration, velocity and total effort.
        configuration_offset: Start of the velocity aligned configuration slice.
        num_dofs: Generalized velocity width.
        motion_workspace: Local motion increments and world poses.
        dynamics_workspace: Mass descriptors, passive effort and armature.
        factors: Elimination order and reusable factors.
        impedance_workspace: Impedance directions and reduced solve buffers.
        result: Corrected acceleration buffer.
        status_codes: Per-world status.

    Returns:
        None. Factor each local inertia with reverse LDL elimination. A
        nonpositive pivot fails even when the applied load vanishes.
    """
    world = first_world + wp.tid()
    solve_recursive_dynamics(
        world,
        packed_params,
        configuration_offset,
        num_dofs,
        motion_workspace,
        dynamics_workspace,
        factors,
        result,
        status_codes,
    )
    _solve_impedance_efforts(
        world,
        impedance_workspace,
        factors,
        block_columns(motion_workspace, factors.boundary_vectors),
        packed_params,
        configuration_offset,
        dynamics_workspace.dt,
        result,
        status_codes,
    )
