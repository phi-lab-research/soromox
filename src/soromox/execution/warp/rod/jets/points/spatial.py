"""Direct SE(3) Jet propagation from each PCS segment entrance."""

from typing import Any

import warp as wp

from ..cells.spatial import project_history, transform_cell
from ..common import J, model_at
from ..motion.spatial import SpatialVectorJet, add, apply_transform, initial_column

wp.set_module_options({"enable_backward": False, "max_unroll": 1})


@wp.kernel
def _point_maps(
    models: Any,
    q: wp.array2d[J.scalar],
    v: wp.array2d[J.scalar],
    transforms: wp.array3d[SpatialVectorJet],
):
    """Build independent motion maps at quadrature points and segment tips.

    Args:
        models: PCS descriptors with distances relative to the segment entrance.
        q: Configuration Jets.
        v: Velocity Jets.
        transforms: Relative maps in the shared spatial layout.

    Returns:
        None. Leaves the unused joint slot empty.
    """
    e, point = wp.tid()
    model = model_at(models, e)
    item = point + point // model.cells + 1
    transform_cell(model, q, v, transforms, e, item)


@wp.kernel
def _propagate(
    models: Any,
    q: wp.array2d[J.scalar],
    v: wp.array2d[J.scalar],
    transforms: wp.array3d[SpatialVectorJet],
    history: wp.array3d[SpatialVectorJet],
    jacobian_only: bool,
):
    """Transport one column to all points, advancing only at the tip.

    Args:
        models: Prepared spatial rod descriptors.
        q: Configuration Jets.
        v: Velocity Jets.
        transforms: Point maps relative to each segment entrance.
        history: Body columns for projection.
        jacobian_only: Omit the velocity, bias and gravity for inertia actions.

    Returns:
        None. Stores each point directly without a second entrance workspace.
    """
    lane = wp.tid()
    n = v.shape[1]
    width = n if jacobian_only else n + 1
    e, col = lane // width, lane % width
    if e >= v.shape[0]:
        e, col = lane - v.shape[0] * width, n
    elif col == n:
        col = n + 1
    model = model_at(models, e)
    y, a = initial_column(model, q, v, e, col)
    base = 6 if model.floating else 0
    # An internal PCS coordinate first contributes at its own segment.
    # Earlier columns vanish, and on that segment the local column is exact.
    upstream = col < base or col >= n
    for segment in range(model.segment_lengths.shape[0]):
        local = wp.int32(-1)
        if not upstream:
            for k in range(model.link_local_to_global.shape[1]):
                if model.link_local_to_global[segment, k] == col - base:
                    local = k
        count = (
            model.points
            if segment + 1 == model.segment_lengths.shape[0]
            else model.cells
        )
        for point in range(count):
            item = segment * (model.cells + 1) + point + 1
            value = SpatialVectorJet()
            bias = SpatialVectorJet()
            if upstream:
                x1, x2, x3 = (
                    transforms[e, item, 0],
                    transforms[e, item, 1],
                    transforms[e, item, 2],
                )
                value = apply_transform(x1, x2, x3, y)
                if col == n:
                    value = add(value, transforms[e, item, 3])
                    derivative = apply_transform(
                        transforms[e, item, 4],
                        transforms[e, item, 5],
                        transforms[e, item, 6],
                        y,
                    )
                    bias = add(
                        add(apply_transform(x1, x2, x3, a), derivative),
                        transforms[e, item, 7],
                    )
            elif local >= 0:
                value = transforms[e, item, 8 + local]
            if point < model.points:
                row = segment * model.points + point
                history[e, row, col] = value
                if col == n:
                    history[e, row, n + 2] = bias
            if point == model.cells - 1:
                y, a = value, bias
        upstream = upstream or local >= 0


def schedule(record, model, q, v, outputs, states, *, action, primal=None):
    """Bind a direct point sweep and the shared SE(3) projection.

    Args:
        record: Append launches for replay.
        model: PCS point data in the spatial operator layout.
        q: Configuration Jets.
        v: Velocity Jets.
        outputs: Requested dynamics values and directions.
        states: Number of independent configurations.
        action: Optional inertia product.
        primal: Optional forward solve and terms.

    Returns:
        Body columns at the quadrature points.
    """
    batch, n = v.shape
    segments = model.segment_lengths.shape[0]
    history = wp.empty(
        (batch, model.weighted_masses.shape[0], n + 3),
        dtype=SpatialVectorJet,
        device=v.device,
    )
    transforms = wp.empty(
        (batch, segments * (model.cells + 1), 8 + model.link_local_to_global.shape[1]),
        dtype=SpatialVectorJet,
        device=v.device,
    )
    count = (segments - 1) * model.cells + model.points
    record(_point_maps, (batch, count), q, v, transforms)
    only = outputs.bias is None
    record(_propagate, batch * (n if only else n + 2), q, v, transforms, history, only)
    return project_history(
        record, history, outputs, states, action=action, primal=primal
    )
