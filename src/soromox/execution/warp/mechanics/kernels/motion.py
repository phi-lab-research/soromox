# ruff: noqa: UP018
"""Independent local motion followed by ordered spatial composition."""

import warp as wp

from ....mechanics import traversal
from ....status import StatusCode
from ...math.spatial import Vec6d
from ..assembly import Dynamics, joint_terms
from ..kinematics import (
    Motion,
    Path,
    active_columns,
    compose_velocity_and_bias_acceleration,
    eval_increment,
    transport,
)

wp.set_module_options({"enable_backward": False})
_INVALID_INPUT = wp.constant(int(StatusCode.INVALID_INPUT))


@wp.kernel
def evaluate_increments_kernel(
    packed_params: wp.array2d[wp.float64],
    offset: int,
    num_dofs: int,
    path: Path,
    valid: wp.array2d[int],
) -> None:
    """Evaluate relative motion concurrently over increments and worlds.

    Launch (increments, worlds) threads. Each writes one relative motion
    and validity flag before composition on the same stream.

    Args:
        packed_params: Current physical parameters, state and applied load.
        offset: Configuration start adjusted for floating coordinates.
        num_dofs: Generalized velocity width.
        path: Descriptors and reusable motion buffers.
        valid: One validity flag per increment and world.

    Returns:
        None. Store local poses, rates, bias accelerations and active columns in the path.
    """
    index, world = wp.tid()
    identity = Motion()
    identity.rotation = wp.diag(wp.vec3d(wp.float64(1.0)))
    ok = eval_increment(
        path,
        packed_params,
        world,
        offset,
        num_dofs,
        index + 1,
        identity,
        True,
        True,
        True,
    )
    valid[index, world] = wp.where(ok, 1, 0)


@wp.func
def compose_pose(path: Path, world: int, node: int, base: Motion) -> None:
    """Compose a relative pose and both motion derivatives.

    Args:
        path: Relative increments and world motion storage.
        world: Local world.
        node: Current increment.
        base: Motion at its parent.

    Returns:
        None. Store the world motion at the node.
    """
    local = path.poses[world, node]
    current = Motion()
    current.rotation = base.rotation * local.rotation
    current.position = base.position + base.rotation * local.position
    composed_velocity, bias_acceleration = compose_velocity_and_bias_acceleration(
        base, local.velocity, local.bias_acceleration
    )
    current.velocity = composed_velocity
    current.bias_acceleration = bias_acceleration
    path.poses[world, node] = current


@wp.func
def initialize_motion(
    packed_params: wp.array2d[wp.float64],
    offset: int,
    num_dofs: int,
    path: Path,
    data: Dynamics,
    valid: wp.array2d[int],
    world: int,
) -> bool:
    """Initialize a world before composing its motion increments.

    Args:
        packed_params: Packed inputs.
        offset: Velocity-aligned configuration start.
        num_dofs: Velocity width.
        path: Motion storage.
        data: Joint and effort buffers.
        valid: Validity of each local increment.
        world: Group row.

    Returns:
        Whether the inputs, joint parameters and increments are valid.
    """
    root = Motion()
    root.rotation = wp.diag(wp.vec3d(wp.float64(1.0)))
    path.poses[world, 0] = root
    for j in range(path.columns.shape[2]):
        path.columns[world, 0, j] = Vec6d()
    ok = joint_terms(data, packed_params, world, offset, num_dofs)
    for j in range(packed_params.shape[1]):
        if not wp.isfinite(packed_params[world, j]):
            ok = False
    for node in range(1, path.steps.shape[0]):
        if valid[node - 1, world] == 0:
            ok = False
    return ok


@wp.kernel
def compose_motion_kernel(
    packed_params: wp.array2d[wp.float64],
    offset: int,
    num_dofs: int,
    path: Path,
    data: Dynamics,
    valid: wp.array2d[int],
    status_codes: wp.array[int],
) -> None:
    """Compose increments in traversal order and initialize joint loads.

    Launch one thread per world after increment evaluation. Each thread
    replaces local poses in parent order and writes joint terms and status.

    Args:
        packed_params: Packed group inputs.
        offset: Configuration start adjusted for floating coordinates.
        num_dofs: Generalized velocity width.
        path: Local increments in parent order, with the identity at node zero.
        data: Joint metadata and generalized terms.
        valid: Validity of each local increment.
        status_codes: Diagnostics in group order.

    Returns:
        None. Replace each increment with its spatial motion before visiting children.
    """
    world = wp.tid()
    ok = initialize_motion(packed_params, offset, num_dofs, path, data, valid, world)
    for node in range(1, path.steps.shape[0]):
        parent = int(path.steps[node, traversal.PARENT])
        start, stop = active_columns(path, node)
        base = path.poses[world, parent]
        compose_pose(path, world, node, base)
        for j in range(num_dofs):
            column = path.columns[world, parent, j]
            if j >= start and j < stop:
                column += transport(base, path.columns[world, node, j])
            path.columns[world, node, j] = column
    status_codes[world] = wp.where(ok, 0, _INVALID_INPUT)
