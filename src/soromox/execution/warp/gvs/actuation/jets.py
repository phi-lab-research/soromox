"""Forward derivatives of distributed threadlike actuator forces."""

import warp as wp

from ...rod.jets import J, Spatial, accumulate, physical_operand, seeded, strain_pair
from ..recorded.actuation import _RecordedThreadlikeData

wp.set_module_options({"enable_backward": False, "max_unroll": 1})


@wp.kernel
def _force(
    d: _RecordedThreadlikeData,
    q: wp.array2d[J.scalar],
    u: wp.array2d[J.scalar],
    basis: wp.array4d[J.scalar],
    physical: wp.array2d[J.scalar],
    weights: wp.array2d[J.scalar],
    lengths: wp.array[J.scalar],
    out: wp.array2d[wp.float64],
    tangent: wp.array2d[wp.float64],
):
    """Project each routed wrench on a strain column and sum its quadrature."""
    i = wp.tid()
    total = J.constant(wp.float64(0.0))
    for s in range(physical.shape[0]):
        local = d.global_mapping[s, i]
        if local >= 0:
            for p in range(physical.shape[1]):
                x, b = Spatial(), Spatial()
                if d.field.kinds.shape[0] > 0:
                    x, b = strain_pair(
                        d.field, d.local_mapping, q, s, d.points[s, p], lengths[s], i
                    )
                else:
                    for r in range(6):
                        b = accumulate(b, r, basis[s, p, r, local])
                        for k in range(d.local_mapping.shape[1]):
                            j = d.local_mapping[s, k]
                            if j >= 0:
                                x = accumulate(x, r, q[0, j] * basis[s, p, r, k])
                for r in range(6):
                    x = accumulate(x, r, J.constant(d.reference[s, p, r]))
                for path in range(d.scales.shape[0]):
                    if s >= d.starts[path] and s <= d.ends[path]:
                        slope = wp.vec3d(
                            d.slopes[path, 0], d.slopes[path, 1], d.slopes[path, 2]
                        )
                        origin = wp.vec3d(
                            d.intercepts[path, 0],
                            d.intercepts[path, 1],
                            d.intercepts[path, 2],
                        )
                        offset = origin + physical[s, p] * slope
                        raw = slope + wp.cross(x.w, offset) + x.u
                        norm = wp.length(raw)
                        if wp.value(norm) > d.eps[0]:
                            direction = raw / norm
                            effort = wp.dot(b.w, wp.cross(offset, direction)) + wp.dot(
                                b.u, direction
                            )
                            total += (
                                effort * weights[s, p] * d.scales[path] * u[0, path]
                            )
    out[0, i] = total.value
    tangent[0, i] = total.grad[0]


def evaluate(owner, q, u, dq, du, parameters):
    """Bind one rod and evaluate force and its directional derivative."""
    from ...evaluator import _check_array, _require_forward_mode

    _require_forward_mode()
    shape = owner.shapes["force"]
    for a in (q, dq):
        _check_array(a, (1, owner.offset + shape[1]), owner.device)
    for a in (u, du):
        _check_array(a, (1, owner.coordinate_scales.shape[0]), owner.device)
    batch = owner._batch
    physical = (
        physical_operand(parameters, name, default)
        for name, default in zip(batch.parameter_names, batch.defaults[0], strict=True)
    )
    data = owner._frame(q, u, batch.defaults[0], None)
    out = wp.empty(shape, dtype=wp.float64, device=owner.device)
    tangent = wp.empty_like(out)
    jets = seeded(q, dq)
    if owner.offset:
        jets = jets[:, owner.offset :]
    wp.launch(
        _force,
        shape[1],
        [data, jets, seeded(u, du), *map(seeded, physical), out, tangent],
        device=owner.device,
    )
    return out, tangent
