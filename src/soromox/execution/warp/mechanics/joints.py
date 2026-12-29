"""Joint screws in the parent anchor frame."""

import warp as wp

from ...mechanics import traversal
from ..math.spatial import Vec6d


@wp.func
def eval_joint_motion(
    packed_params: wp.array2d[wp.float64], local_world_id: int, field: int, kind: int
) -> Vec6d:
    """Read a joint axis as a spatial motion column.

    Args:
        packed_params: World rows of physical inputs.
        local_world_id: Group row.
        field: Axis offset.
        kind: Revolute, prismatic or screw motion.

    Returns:
        Angular and linear velocity per unit coordinate rate.
    """
    screw = Vec6d()
    offset = wp.where(kind == traversal.PRISMATIC, 3, 0)
    for i in range(3):
        screw[offset + i] = packed_params[local_world_id, field + i]
    if kind == traversal.SCREW:
        pitch = packed_params[local_world_id, field + 3]
        for i in range(3):
            screw[3 + i] = pitch * screw[i]
    return screw
