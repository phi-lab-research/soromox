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
        kind: Revolute or prismatic motion.

    Returns:
        Unit angular or linear screw.
    """
    screw = Vec6d()
    offset = wp.where(kind == traversal.PRISMATIC, 3, 0)
    for i in range(3):
        screw[offset + i] = packed_params[local_world_id, field + i]
    return screw
