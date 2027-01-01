"""Sample material strain along a backbone interval."""

import warp as wp

from ...mechanics import traversal
from ..math.spatial import Vec6d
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
    velocity_offset: int,
    compute_rates: bool,
) -> tuple[Samples, Vec6d, Vec6d, bool]:
    """Clip a backbone interval and evaluate its strain samples.

    Args:
        steps: Increment descriptors.
        strain_basis: Shared strain component maps and mode values.
        packed_params: World rows of physical fields followed by state.
        local_world_id: Group row.
        node: Current step.
        offset: First configuration column.
        coordinate: Endpoint in meters or fractions.
        velocity_offset: First velocity column in the packed state.
        compute_rates: Accumulate rates with the same basis samples as strain.

    Returns:
        Interval length in meters, sample locations and strains in a Samples
        record, both strain rates and the domain validity flag. Constant strain uses only
        the left strain. Variable strain uses both Gauss points.
    """
    field = int(steps[node, traversal.FIELD])
    length = packed_params[local_world_id, field]
    end = coordinate
    if int(steps[node, traversal.IS_ABSOLUTE_ABSCISSA]) == 1:
        end = coordinate / length
    lo = steps[node, traversal.LOWER]
    span = wp.clamp(end, lo, steps[node, traversal.UPPER]) - lo
    left_rate = Vec6d()
    right_rate = Vec6d()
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
        return samples, left_rate, right_rate, False
    variable = int(steps[node, traversal.IS_VARIABLE_STRAIN]) != 0
    if variable:
        samples.right = samples.left
    values = strain_basis.contractions
    if values.shape[0] > 0 and steps[node, traversal.SAMPLE_START] >= wp.float64(0.0):
        for component in range(6):
            slot = strain_basis.component_slots[node, component]
            if slot >= 0:
                samples.left[component] = values[slot, 0, local_world_id]
                if variable:
                    samples.right[component] = values[slot, 1, local_world_id]
                if compute_rates:
                    left_rate[component] = values[slot, 2, local_world_id]
                    if variable:
                        right_rate[component] = values[slot, 3, local_world_id]
    else:
        for k in range(
            int(steps[node, traversal.START]), int(steps[node, traversal.STOP])
        ):
            q = packed_params[local_world_id, offset + k]
            left = strain_basis_column(
                steps,
                strain_basis,
                local_world_id,
                length,
                node,
                k,
                samples.first,
                traversal.LEFT,
            )
            samples.left += left * q
            if compute_rates:
                left_rate += left * packed_params[local_world_id, velocity_offset + k]
            if variable:
                right = strain_basis_column(
                    steps,
                    strain_basis,
                    local_world_id,
                    length,
                    node,
                    k,
                    samples.second,
                    traversal.RIGHT,
                )
                samples.right += right * q
                if compute_rates:
                    right_rate += (
                        right * packed_params[local_world_id, velocity_offset + k]
                    )
    valid = (
        length > wp.float64(0.0) and end >= wp.float64(0.0) and end <= wp.float64(1.0)
    )
    return samples, left_rate, right_rate, valid
