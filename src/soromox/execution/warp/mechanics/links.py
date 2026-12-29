"""Sample material strain along a backbone interval."""

import warp as wp

from ...mechanics import traversal
from .magnus import Samples
from .strain_basis import StrainBasisTable, strain_basis_column


@wp.func
def eval_link_motion(
    steps: wp.array2d[wp.float64],
    strain_basis: StrainBasisTable,
    packed_params: wp.array2d[wp.float64],
    local_world_id: int,
    node: int,
    offset: int,
    coordinate: wp.float64,
) -> tuple[Samples, bool]:
    """Clip a backbone interval and evaluate its strain samples.

    Args:
        steps: Increment descriptors.
        strain_basis: Shared strain component maps and mode values.
        packed_params: World rows of physical fields followed by state.
        local_world_id: Group row.
        node: Current step.
        offset: First configuration column.
        coordinate: Endpoint in meters or fractions.

    Returns:
        Interval length in meters, sample locations and strains in a Samples
        record, then the domain validity flag. Constant strain uses only
        the left strain. Variable strain uses both Gauss points.
    """
    field = int(steps[node, traversal.FIELD])
    length = packed_params[local_world_id, field]
    end = coordinate
    if int(steps[node, traversal.IS_ABSOLUTE_ABSCISSA]) == 1:
        end = coordinate / length
    lo = steps[node, traversal.LOWER]
    span = wp.clamp(end, lo, steps[node, traversal.UPPER]) - lo
    samples = Samples()
    samples.length = length * span
    samples.first = lo + span * wp.float64(0.21132486540518713)
    samples.second = lo + span * wp.float64(0.7886751345948129)
    for i in range(6):
        samples.left[i] = packed_params[local_world_id, field + 1 + i]
    if int(steps[node, traversal.IS_PLANAR]) == 1 and (
        samples.left[0] != wp.float64(0.0)
        or samples.left[1] != wp.float64(0.0)
        or samples.left[5] != wp.float64(0.0)
    ):
        return samples, False
    if int(steps[node, traversal.IS_VARIABLE_STRAIN]) == 0:
        for k in range(
            int(steps[node, traversal.START]), int(steps[node, traversal.STOP])
        ):
            samples.left += (
                strain_basis_column(
                    steps,
                    strain_basis,
                    local_world_id,
                    length,
                    node,
                    k,
                    samples.first,
                    traversal.LEFT,
                )
                * packed_params[local_world_id, offset + k]
            )
        return samples, length > wp.float64(0.0) and end >= wp.float64(
            0.0
        ) and end <= wp.float64(1.0)
    samples.right = samples.left
    for k in range(int(steps[node, traversal.START]), int(steps[node, traversal.STOP])):
        q = packed_params[local_world_id, offset + k]
        samples.left = (
            samples.left
            + strain_basis_column(
                steps,
                strain_basis,
                local_world_id,
                length,
                node,
                k,
                samples.first,
                traversal.LEFT,
            )
            * q
        )
        samples.right = (
            samples.right
            + strain_basis_column(
                steps,
                strain_basis,
                local_world_id,
                length,
                node,
                k,
                samples.second,
                traversal.RIGHT,
            )
            * q
        )
    return samples, length > wp.float64(0.0) and end >= wp.float64(
        0.0
    ) and end <= wp.float64(1.0)
