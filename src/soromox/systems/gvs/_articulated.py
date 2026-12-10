"""GVS layout adapter for shared spatial block elimination."""

from soromox.systems import _articulated
from soromox.systems.components.inertia import has_custom_inertia
from soromox.systems.gvs.primitives import Joint


def factor(model, nodes, base_j):
    """Prepare reusable GVS inertia factors.

    Args:
        model: GVS model with static segment layout.
        nodes: Local body operators and inertias.
        base_j: Root body velocity map.

    Returns:
        Callable solving vector or matrix inertia right-hand sides.
    """
    structure = model.structure.segments
    widths = []
    counts = []
    previous = 0
    for i, segment in enumerate(structure):
        widths.append(model.active_dof_prefixes[i] - previous)
        previous = model.active_dof_prefixes[i]
        joint = min(Joint.DICT_JOINT_TYPE_DOF[segment.joint.type], model.max_dof)
        count = int(joint > 0) + segment.num_gauss_points + 1
        if i == model.num_segments - 1 and not has_custom_inertia(model.params.link):
            count -= 1
        counts.append(count)
    return _articulated.factor(model, nodes, base_j, widths, counts)
