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
    """Map yaw directions to quaternion tangents at the current base pose.

    Args:
        q: Planar states with yaw followed by XY translation.
        dq: Direction rows grouped by state.
        out: Zeroed spatial rows for quaternion, translation and internal seeds.

    Returns:
        None. Writes the quaternion tangent at each state and copies the remaining
        seeds.
    """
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
    """Keep principal yaw, XY position and the corresponding twist rows.

    Args:
        floating: Whether the state includes a moving base.
        transforms: Spatial transforms at the sample points.
        jac: Spatial inertial Jacobians, if requested.
        dtransforms: Optional transform directions.
        djac: Optional spatial Jacobian directions.
        poses: Destination for principal yaw and XY position.
        columns: Destination for the planar Jacobian rows and active columns.
        dposes: Destination for pose directions, if requested.
        dcolumns: Destination for Jacobian directions, if requested.

    Returns:
        None. Writes the requested quantities at one sample in one row.
    """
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
    """Project values and optional derivatives into supplied planar buffers.

    Args:
        floating: Whether the state includes a moving base.
        spatial: Spatial transforms and optional inertial Jacobians.
        outputs: Planar pose and Jacobian buffers.
        directions: Optional spatial transform and Jacobian directions.
        tangents: Planar destinations for the requested directions.

    Returns:
        None. Fills the supplied buffers in sample order.
    """
    target = outputs.poses if outputs.poses is not None else outputs.inertial_jacobians
    wp.launch(
        _project,
        target.shape[:2],
        [floating, *spatial, *directions],
        [*outputs, *tangents],
        device=target.device,
    )


def _buffers(model, rows, count, operation, device):
    """Allocate the spatial quantities needed for planar projection.

    Args:
        model: Planar GVS view of the source rod.
        rows: Number of rows, including repeated states for directional calls.
        count: Material points per rod.
        operation: Requested outputs: pose, Jacobian or both.
        device: Warp device that owns the arrays.

    Returns:
        Spatial sample arrays with None for each omitted quantity.
    """

    def buffer(*shape):
        """Allocate a sample array with the batch and point axes first.

        Args:
            *shape: Trailing dimensions of one transform or Jacobian.

        Returns:
            A contiguous FP64 Warp array.
        """
        return wp.empty((rows, count, *shape), dtype=wp.float64, device=device)

    return Kinematics(
        None if operation == "jacobian" else buffer(4, 4),
        None if operation == "pose" else buffer(6, model.spatial.num_velocities),
    )


def _configuration(model, states, device):
    """Reserve spatial configurations only for floating bases.

    Args:
        model: Planar GVS view of the source rod.
        states: Number of rows, including repeated states for directional calls.
        device: Warp device that owns the arrays.

    Returns:
        Zeroed spatial rows, or None when internal coordinates already match.
    """
    if model.floating_base:
        return wp.zeros(
            (states, model.spatial.num_coordinates), dtype=wp.float64, device=device
        )
    return None


def _lift(q, out):
    """Embed yaw and XY translation while preserving internal coordinates.

    Args:
        q: Planar configuration rows.
        out: Zeroed spatial storage, or None for a fixed base.

    Returns:
        The spatial buffer for a floating base, otherwise the original array.
    """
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
    """Bind a spatial sampler and reuse the planar projection buffers.

    Args:
        sample: Prepared spatial launch for the original GVS cells.
        model: Planar GVS view of the source rod.
        batch_size: Number of independent configurations.
        device: Warp device that owns the arrays.
        count: Material points per rod.
        operation: Requested outputs: pose, Jacobian or both.

    Returns:
        A callable accepting configurations, distances and output arrays.
    """
    values = _buffers(model, batch_size, count, operation, device)
    buffers = tuple(x for x in values if x is not None)
    state = _configuration(model, batch_size, device)

    def launch(q, s, outputs):
        """Evaluate and project one batch at the supplied distances.

        Args:
            q: Planar configurations.
            s: Material distances from the base in metres.
            outputs: Requested arrays in pose then Jacobian order.

        Returns:
            None. Writes each requested planar quantity.
        """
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
        """Allocate reusable state and sample storage for one directional plan.

        Args:
            sampler: Spatial sampler with fixed material locations.
            model: Planar GVS view of the source rod.
            states: Number of independent configurations.
            rows: Total number of directions across all states.
            device: Warp device that owns the arrays.
        """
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
        """Differentiate sampled poses and Jacobians in planar coordinates.

        Args:
            q: Planar configurations of shape (E, Nq).
            dq: Configuration seeds of shape (E * D, Nq) grouped by state.
            outputs: Planar sample values repeated for each direction.
            tangents: Directional pose and Jacobian buffers.
            parameters: Prepared physical Jets, or None for the original rod.

        Returns:
            None. Projects the spatial values and directions into the caller's arrays.
        """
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
