"""Actuation expressions for trial configurations and actuator states."""

import numpy as np

from .... import model as sm
from ...actuation.layout import span_layout
from ...queries import UnsupportedQueryError
from ..math.expressions import ExpressionGraph, cos, cross, positive, sin, sqrt
from ..math.expressions.spatial import configuration_rate


def eval_actuation(
    graph: ExpressionGraph,
    model: sm.Model,
    params: dict[tuple, np.ndarray],
    q: np.ndarray,
    z: np.ndarray,
    control: dict[tuple, np.ndarray] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Project joint efforts and tendon tensions into generalized forces.

    Args:
        graph: Graph used to differentiate tendon shortening.
        model: Mechanism defining actuator order and state slices.
        params: Symbolic parameters keyed by model, entity and field.
        q: Generalized configuration of the mechanism.
        z: Continuous filter values in actuator state order.
        control: Command expressions by actuator, or None for zero commands.

    Returns:
        Generalized force vector and continuous actuator rates per second.

    Raises:
        UnsupportedQueryError: If a drive specifies command or effort limits.
    """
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
        if isinstance(target, sm.JointTransmission):
            for joint, coefficient in zip(
                target.joints, target.coefficients, strict=True
            ):
                ratio = (
                    params[model, drive, "gear"].item()
                    if len(target.joints) == 1
                    else coefficient
                )
                force[model._scalar_joint_layouts[joint].v.start] += u * ratio
        else:
            coordinate = 0.0
            for span in target.route.elements:
                if not isinstance(span, sm.Span) or isinstance(
                    span.routing, sm.routing.ShortestPath
                ):
                    raise UnsupportedQueryError(
                        "Warp products through frame chords are unavailable"
                    )
                plan = span_layout(model, span)
                length = params[model, plan.link, "length"].item()
                ref = params[model, plan.link, "reference_strain"]
                for node, basis in zip(plan.nodes, plan.basis, strict=True):
                    weight, distance, y, z0, dy, dz, sign, profile = node
                    if model[
                        plan.link
                    ].layout.spatial_discretization.normalize_rotation:
                        basis = basis.astype(object)
                        basis[:, :3] /= length
                    strain = ref + basis.T @ q[plan.q]
                    slope = np.array([0.0, dy, dz], object)
                    offset = np.array([0.0, y, z0], object) + slope * (
                        distance * length
                    )
                    if profile == 1:
                        offset = np.array([0.0, y, z0], object)
                        slope = slope / length
                    elif profile == 2:
                        angle = z0 + length * distance * dy
                        a, b = y * cos(angle), y * sin(angle)
                        offset = np.array([0.0, a, b], object)
                        slope = np.array([0.0, -b * dy, a * dy], object)
                    tangent = (strain[3:] + cross(strain[:3], offset)) * sign + slope
                    scale = (
                        params[model, drive, "area"].item()
                        if isinstance(target, sm.Chamber)
                        else target.coordinate_scale
                    )
                    coordinate += scale * length * weight * sqrt(tangent @ tangent)
            for j, direction in enumerate(np.eye(num_dofs)):
                force[j] += (
                    positive(u)
                    * graph.jvp(
                        q, coordinate, tangent=configuration_rate(q, direction)
                    ).item()
                )
    return force, np.asarray(rates, object)
