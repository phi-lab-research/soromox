"""Actuation expressions for trial configurations and actuator states."""

import numpy as np

from .... import model as sm
from ...actuation.layout import custom_spans, span_layout
from ...queries import UnsupportedQueryError
from ...runtime import ModelRuntime
from ..math.expressions import ExpressionGraph, cos, cross, positive, sin, sqrt
from ..math.expressions.graph import Scalar
from ..math.expressions.spatial import configuration_rate
from ..mechanics.expressions.kinematics import attachment_pose


def eval_actuation(
    graph: ExpressionGraph,
    run: ModelRuntime,
    params: dict[tuple, np.ndarray],
    q: np.ndarray,
    z: np.ndarray,
    control: dict[tuple, np.ndarray] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Project coordinate efforts and tendon tensions into generalized forces.

    Args:
        graph: Graph used to differentiate tendon shortening.
        run: Runtime defining actuator order and world samples.
        params: Symbolic parameters keyed by model, entity and field.
        q: Generalized configuration of the mechanism.
        z: Continuous filter values in actuator state order.
        control: Command expressions by actuator, or None for zero commands.

    Returns:
        Generalized force vector and continuous actuator rates per second.

    Raises:
        UnsupportedQueryError: If a drive specifies command or effort limits.
    """
    model = run.models[0]
    num_dofs = model.num_generalized_velocities
    force = np.zeros(num_dofs, object)
    rates = []
    for drive in model.spec.actuators:
        target = drive.transmissions[0]
        u = control[model, drive, "u"][0] if control else 0.0
        if drive.command_ranges or drive.effort_ranges:
            raise UnsupportedQueryError(
                "Warp products through bounded efforts are unavailable"
            )
        if isinstance(target, sm.ThreadlikeTransmission):
            u = positive(u)
        if drive.command_filter:
            old = z[model[drive].actuator_state.start]
            rates.append((u - old) / params[model, drive, "time_constant"].item())
            u = old
        if isinstance(target, sm.FixedRatioTransmission):
            for selector, coefficient in zip(
                target.coordinates, target.coefficients, strict=True
            ):
                ratio = (
                    params[model, drive, "gear"].item()
                    if len(target.coordinates) == 1
                    else coefficient
                )
                force[model[selector].v.start] += u * ratio
        else:
            coordinate = transmission_coordinate(run, graph, params, q, drive, 0)
            for j, direction in enumerate(np.eye(num_dofs)):
                force[j] += (
                    positive(u)
                    * graph.jvp(
                        q, coordinate, tangent=configuration_rate(q, direction)
                    ).item()
                )
    return force, np.asarray(rates, object)


def transmission_coordinate(
    runtime: ModelRuntime,
    graph: ExpressionGraph,
    params: dict,
    q: np.ndarray,
    drive: sm.ActuatorSpec,
    channel: int,
) -> Scalar:
    """Record the displacement conjugate to one scalar effort.

    Args:
        runtime: Runtime of the mechanism.
        graph: Shared scalar expressions.
        params: Physical fields.
        q: Generalized configuration.
        drive: Owner of the transmission.
        channel: Local effort channel.

    Returns:
        Signed displacement or volume in SI units.
    """
    model = runtime.models[0]
    target = drive.transmissions[channel]
    if isinstance(target, sm.FixedRatioTransmission):
        value = target.offset
        for selector, ratio in zip(
            target.coordinates, target.coefficients, strict=True
        ):
            if len(target.coordinates) == 1 and len(drive.transmissions) == 1:
                ratio = params[model, drive, "gear"].item()
            value += ratio * q[model[selector].q.start]
        return value
    coordinate = 0.0
    previous = None
    scale = (
        params[model, drive, "area"].item()
        if isinstance(target, sm.Chamber) and len(drive.transmissions) == 1
        else target.coordinate_scale
    )
    for span in target.route.elements:
        if isinstance(span, sm.Guide):
            first = previous
            previous = span.frame
            if first is None:
                continue
            last = span.frame
        elif isinstance(span.routing, sm.routing.ShortestPath):
            if span.routing.constraint is not None:
                raise UnsupportedQueryError(
                    "Constrained shortest path routing requires a channel solver"
                )
            first, last = span.start, span.end
            previous = None
        else:
            first = None
            previous = None
        if first is not None:
            delta = (
                attachment_pose(runtime, graph, params, q, last)[:3, 3]
                - attachment_pose(runtime, graph, params, q, first)[:3, 3]
            )
            coordinate += scale * sqrt(delta @ delta)
            continue
        span_samples = span_layout(model, span)
        length = params[model, span_samples.link, "length"].item()
        ref = params[model, span_samples.link, "reference_strain"]
        sample_key = custom_spans(model).get(span)
        for i, (node, basis) in enumerate(
            zip(span_samples.nodes, span_samples.basis, strict=True)
        ):
            weight, distance, y, z0, dy, dz, sign, profile = node
            if sample_key is not None:
                y, z0, dy, dz = params[sample_key].reshape(-1, 4)[i]
            if model[
                span_samples.link
            ].layout.spatial_discretization.normalize_rotation:
                basis = basis.astype(object)
                basis[:, :3] /= length
            strain = ref + basis.T @ q[span_samples.q]
            slope = np.array([0.0, dy, dz], object)
            offset = np.array([0.0, y, z0], object) + slope * (distance * length)
            if profile == 1:
                offset = np.array([0.0, y, z0], object)
                slope = slope / length
            elif profile == 2:
                angle = z0 + length * distance * dy
                a, b = y * cos(angle), y * sin(angle)
                offset = np.array([0.0, a, b], object)
                slope = np.array([0.0, -b * dy, a * dy], object)
            tangent = (strain[3:] + cross(strain[:3], offset)) * sign + slope
            coordinate += scale * length * weight * sqrt(tangent @ tangent)
    return coordinate
