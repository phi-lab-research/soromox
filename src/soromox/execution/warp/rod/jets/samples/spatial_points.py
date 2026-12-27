"""SE(3) sample increments for constant strain segments."""

import warp as wp

from ..cells.spatial import SpatialRodJetData
from ..common import J
from ..motion.spatial import SpatialVectorJet, accumulate, scale


@wp.func
def point_increment(
    model: SpatialRodJetData,
    q: wp.array2d[J.scalar],
    row: int,
    segment: int,
    fraction: wp.float64,
    column: int,
):
    """Integrate one segment directly to the tip or the requested point.

    Args:
        model: Spatial PCS basis and length Jets.
        q: Configuration Jets.
        row: State and direction row.
        segment: Segment containing the point.
        fraction: Normalized distance from its entrance.
        column: Velocity column in the public layout.

    Returns:
        Integrated twist and its local source for the selected column.
    """
    item = segment * model.cells
    x, b = SpatialVectorJet(), SpatialVectorJet()
    for axis in range(6):
        x = accumulate(x, axis, J.constant(model.link_reference_z1[item, axis]))
    for local in range(model.link_local_to_global.shape[1]):
        index = model.link_local_to_global[segment, local]
        if index >= 0:
            r = model.link_basis_rows[segment, local]
            basis = model.link_basis_z1_values[item, local]
            x = accumulate(x, r, basis * q[row, index + 7 * int(model.floating)])
            if index + 6 * int(model.floating) == column:
                b = accumulate(b, r, basis)
    distance = model.segment_lengths[segment] * fraction
    return scale(x, distance), scale(b, distance)
