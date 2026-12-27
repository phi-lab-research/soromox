# ruff: noqa: UP018
"""Restrict the shared GVS material sampler and its variations to XY."""

import warp as wp

from ...outputs import Kinematics
from ...rod import planar_projection as planar
from ...rod.jets import J
from ...rod.jets.samples import spatial as spatial_samples


@wp.kernel(enable_backward=False)
def _lift_direction(
    q: wp.array2d[wp.float64], dq: wp.array2d[wp.float64], out: wp.array2d[wp.float64]
):
    """Push yaw seeds through the scalar-last unit quaternion."""
    row = wp.tid()
    state = row // (dq.shape[0] // q.shape[0])
    half = q[state, 0] * wp.float64(0.5)
    scale = dq[row, 0] * wp.float64(0.5)
    out[row, 2] = wp.cos(half) * scale
    out[row, 3] = -wp.sin(half) * scale
    out[row, 4] = dq[row, 1]
    out[row, 5] = dq[row, 2]
    for i in range(3, dq.shape[1]):
        out[row, i + 4] = dq[row, i]


@wp.kernel
def _project(
    floating: bool,
    transforms: wp.array4d[wp.float64],
    jac: wp.array4d[wp.float64],
    dtransforms: wp.array4d[wp.float64],
    djac: wp.array4d[wp.float64],
    poses: wp.array3d[wp.float64],
    columns: wp.array4d[wp.float64],
    dposes: wp.array3d[wp.float64],
    dcolumns: wp.array4d[wp.float64],
):
    """Keep principal yaw, XY position and the corresponding twist rows."""
    e, p = wp.tid()
    if poses:
        c, s = transforms[e, p, 0, 0], transforms[e, p, 1, 0]
        poses[e, p, 0] = wp.atan2(s, c)
        poses[e, p, 1] = transforms[e, p, 0, 3]
        poses[e, p, 2] = transforms[e, p, 1, 3]
        if dposes:
            dposes[e, p, 0] = (
                c * dtransforms[e, p, 1, 0] - s * dtransforms[e, p, 0, 0]
            ) / (c * c + s * s)
            dposes[e, p, 1] = dtransforms[e, p, 0, 3]
            dposes[e, p, 2] = dtransforms[e, p, 1, 3]
    if columns:
        for j in range(columns.shape[3]):
            source = planar._spatial_column(j) if floating else j
            for i in range(3):
                columns[e, p, i, j] = jac[e, p, i + 2, source]
                if dcolumns:
                    dcolumns[e, p, i, j] = djac[e, p, i + 2, source]


def project(
    floating, spatial, outputs, *, directions=(None, None), tangents=(None, None)
):
    """Project values and optional derivatives into supplied planar buffers."""
    target = outputs.poses if outputs.poses is not None else outputs.inertial_jacobians
    wp.launch(
        _project,
        target.shape[:2],
        [floating, *spatial, *directions],
        [*outputs, *tangents],
        device=target.device,
    )


def _buffers(model, rows, count, operation, device):
    def buffer(*shape):
        return wp.empty((rows, count, *shape), dtype=wp.float64, device=device)

    return Kinematics(
        None if operation == "jacobian" else buffer(4, 4),
        None if operation == "pose" else buffer(6, model.spatial.num_velocities),
    )


def _configuration(model, states, device):
    if model.floating_base:
        return wp.zeros(
            (states, model.spatial.num_coordinates), dtype=wp.float64, device=device
        )
    return None


def _lift(q, out):
    if out is None:
        return q
    wp.launch(
        planar.planar_lift_base_kernel,
        q.shape[0],
        [q, None],
        [out, None],
        device=q.device,
    )
    return out


def prepare_planar_kinematics(sample, model, batch_size, device, count, operation):
    """Prepare fixed or runtime material locations with the full tip interval."""
    values = _buffers(model, batch_size, count, operation, device)
    buffers = tuple(x for x in values if x is not None)
    state = _configuration(model, batch_size, device)

    def launch(q, s, outputs):
        sample(_lift(q, state), s, buffers)
        project(
            model.floating_base,
            values,
            Kinematics(
                None if operation == "jacobian" else outputs[0],
                None if operation == "pose" else outputs[-1],
            ),
        )

    return launch


class SampleJVP:
    """Reuse the spatial sampler, including physical directions at partial cells."""

    def __init__(self, sampler, model, states, rows, device):
        self.sampler = sampler
        self.extra = spatial_samples.directional_samples(sampler)
        self.state = wp.empty(
            (rows, model.spatial.num_coordinates), dtype=J.scalar, device=device
        )
        self.q = _configuration(model, states, device)
        self.dq = _configuration(model, rows, device)
        self.values, self.directions = (
            _buffers(model, rows, sampler.num_samples, "both", device) for _ in range(2)
        )

    def __call__(self, q, dq, outputs, tangents, parameters):
        if self.dq is not None:
            wp.launch(_lift_direction, dq.shape[0], [q, dq], [self.dq], device=q.device)
            dq = self.dq
        spatial_samples.launch_kinematics_jvp(
            self.sampler,
            _lift(q, self.q),
            dq,
            self.values,
            self.directions,
            parameters,
            self.state,
            self.extra,
        )
        project(
            self.q is not None,
            self.values,
            outputs,
            directions=self.directions,
            tangents=tangents,
        )
