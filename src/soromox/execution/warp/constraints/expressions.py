"""Differentiate smooth constraints at fixed rank and active set."""

from collections.abc import Callable

import numpy as np

from ....model import ContactConstraint, CoordinateConstraint, TransmissionConstraint
from ...constraints import is_unilateral, width
from ...runtime import ModelRuntime
from ..actuation.expressions import transmission_coordinate
from ..math.expressions import ExpressionGraph, sqrt, step
from ..math.expressions.graph import Scalar
from ..math.expressions.lie_algebra import so3
from ..math.expressions.spatial import (
    configuration_rate,
    retract_configuration,
)
from ..mechanics.expressions.kinematics import (
    attachment_pose,
)


def constrained_acceleration(
    runtime: ModelRuntime,
    graph: ExpressionGraph,
    params: dict,
    q: np.ndarray,
    v: np.ndarray,
    time: np.ndarray,
    free: np.ndarray,
    response: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Enforce the binding rows in physical order.

    Args:
        runtime: Runtime of the model group.
        graph: Shared scalar expressions.
        params: Symbolic physical inputs.
        q: Configuration.
        v: Tangent velocity.
        time: Current clock for moving planes.
        free: Unconstrained acceleration.
        response: Apply the inverse inertia to a load.

    Returns:
        Constrained acceleration at constant rank.
    """
    gap, jac, drift = _constraint_kinematics(runtime, graph, params, q, v, time)
    bias = graph.jvp(q, jac, tangent=configuration_rate(q, v)) @ v
    columns = np.stack([response(row) for row in jac], axis=1)
    return free + _correction(
        runtime, graph, jac, columns, jac @ free + bias, gap, speed=jac @ v + drift
    )


def _constraint_kinematics(
    runtime: ModelRuntime,
    graph: ExpressionGraph,
    params: dict,
    q: np.ndarray,
    v: np.ndarray,
    time: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Record signed gaps and tangent rows at a trial state.

    Args:
        runtime: Runtime of the model group.
        graph: Shared scalar expressions.
        params: Physical fields.
        q: Trial configuration.
        v: Tangent velocity.
        time: Current clock.

    Returns:
        Signed errors, velocity Jacobian and prescribed drift.
    """
    model = runtime.models[0]
    gaps = []
    for closure in model.spec.closures:
        first = attachment_pose(runtime, graph, params, q, closure.first)
        second = attachment_pose(runtime, graph, params, q, closure.second)
        gaps.extend(second[:3, 3] - first[:3, 3])
        if closure.kind == "weld":
            gaps.extend(so3.log(first[:3, :3].T @ second[:3, :3]))
    drift = [0.0] * len(gaps)
    for entry in runtime.constraint_owners[model]:
        if not hasattr(entry, "relation"):
            continue
        sign = -1 if entry.relation == "upper" else 1
        drift.append(
            -entry.normal_speed if isinstance(entry, ContactConstraint) else 0.0
        )
        if isinstance(entry, ContactConstraint):
            point = attachment_pose(runtime, graph, params, q, entry.frame)[:3, 3]
            gaps.append(
                np.asarray(entry.normal) @ point
                - entry.offset
                - entry.normal_speed * time[0]
            )
        elif isinstance(entry, TransmissionConstraint):
            gaps.append(
                transmission_coordinate(
                    runtime, graph, params, q, entry.actuator, entry.channel
                )
                - entry.target
            )
        else:
            gaps.append(q[model[entry.coordinate].q.start] - entry.target)
        gaps[-1] *= sign
    position = np.array(gaps, object)
    jac = np.stack(
        [
            graph.jvp(q, position, tangent=configuration_rate(q, unit))
            for unit in np.eye(len(v))
        ],
        axis=1,
    )
    return position, jac, np.asarray(drift)


def project_trial(
    runtime: ModelRuntime,
    graph: ExpressionGraph,
    params: dict,
    current: tuple[np.ndarray, ...],
    response: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    initial: tuple[np.ndarray, ...] | None = None,
    *,
    max_iterations: int,
    tolerance: float | None,
    num_impacts: int = 0,
) -> tuple[np.ndarray, ...]:
    """Record the same tangent retractions and impact projection as the step.

    Args:
        runtime: Runtime of the model group.
        graph: Shared scalar expressions.
        params: Physical fields.
        current: Time, configuration, velocity and actuator state.
        response: Apply the inertia inverse at a corrected pose.
        initial: Interval start when projecting a final proposal.
        max_iterations: Position correction budget.
        tolerance: Optional absolute position tolerance.
        num_impacts: Most distinct impact times observed in any world.

    Returns:
        Feasible symbolic state.
    """
    time, q, v, z = current
    owners = runtime.constraint_owners[runtime.models[0]]
    if len(v) == 1 and all(isinstance(x, CoordinateConstraint) for x in owners):
        return _interval(
            graph,
            owners,
            current,
            initial,
            1e-11 if runtime.dtype == "float64" else 3e-5,
        )
    if initial is not None and is_unilateral(owners[-1]):
        q, v = _impact(runtime, graph, params, current, initial, response, num_impacts)
    threshold = tolerance or (1e-11 if runtime.dtype == "float64" else 3e-5)
    bilateral = sum(width(x) for x in owners if not is_unilateral(x))
    for index in range(
        1
        if all(isinstance(row, CoordinateConstraint) for row in owners)
        else max_iterations
    ):
        gap, jac, _ = _constraint_kinematics(runtime, graph, params, q, v, time)
        delta = _correction(
            runtime,
            graph,
            jac,
            jac.T,
            gap,
            gap,
            position=True,
            position_tolerance=threshold,
        )
        # Record one tangent projection even when the guess is consistent.
        if index:
            closed = 1.0
            for row, value in enumerate(gap):
                closed *= 1.0 - step(-value - threshold)
                if row < bilateral:
                    closed *= 1.0 - step(value - threshold)
            delta = delta * (1.0 - closed)
        q = retract_configuration(q, delta, 1.0)
    gap, jac, drift = _constraint_kinematics(runtime, graph, params, q, v, time)
    columns = (
        jac.T if len(v) == 1 else np.stack([response(q, v, row) for row in jac], axis=1)
    )
    return (
        time,
        q,
        v + _correction(runtime, graph, jac, columns, jac @ v + drift, gap),
        z,
    )


def _multipliers(
    runtime: ModelRuntime,
    jac: np.ndarray,
    columns: np.ndarray,
    residual: np.ndarray,
    *,
    position: bool = False,
) -> np.ndarray:
    """Eliminate independent constraint rows in declaration order.

    Args:
        runtime: Runtime defining the rank tolerance.
        jac: Tangent rows.
        columns: Responses to transposed rows.
        residual: Uncorrected errors.
        position: Fit redundant linearized position rows before back substitution.

    Returns:
        Multipliers with dependent rows set to zero.
    """
    system = jac @ columns
    tolerance = 1.0e-11 if runtime.dtype == "float64" else 3.0e-5
    threshold = system.diagonal().copy() * tolerance
    rhs = -residual
    inverse_pivots = []
    # Match the primal elimination. A dependent row has a zero multiplier
    # and a safe denominator, including when the original diagonal is zero.
    for i in range(len(rhs)):
        pivot = system[i, i]
        active = step(pivot - threshold[i])
        inverse = active / (pivot * active + (1 - active))
        inverse_pivots.append(inverse)
        system[i, i:] = system[i, i:] * inverse
        rhs[i] = rhs[i] * inverse
        for j in range(i + 1, len(rhs)):
            factor = system[j, i]
            system[j, i:] -= system[i, i:] * factor
            rhs[j] -= factor * rhs[i]
    if position and len(rhs) > 1:
        # The normalized upper triangle is L transpose on independent
        # pivots. Match the least squares fit in the projection kernel.
        basis = np.triu(system)
        fitted = _multipliers(runtime, basis, basis.T, basis @ residual)
        rhs = fitted * np.asarray(inverse_pivots, dtype=object)
    for i in reversed(range(len(rhs))):
        rhs[i] -= system[i, i + 1 :] @ rhs[i + 1 :] if i + 1 < len(rhs) else 0.0
    return rhs


def _correction(
    runtime: ModelRuntime,
    graph: ExpressionGraph,
    jac: np.ndarray,
    columns: np.ndarray,
    residual: np.ndarray,
    gap: np.ndarray,
    *,
    speed: np.ndarray | None = None,
    position: bool = False,
    position_tolerance: float | None = None,
) -> np.ndarray:
    """Record the primal pivot decisions and differentiate only the binding equations.

    Args:
        runtime: Local runtime.
        graph: Recording for switch diagnostics.
        jac: Tangent rows.
        columns: Inertia response or the transpose of the position Jacobian.
        residual: Uncorrected errors.
        gap: Signed gaps or impact eligibility.
        speed: Relative rates for the acceleration problem.
        position: Include all inequalities in position projection.
        position_tolerance: Absolute tolerance for position violations.

    Returns:
        Additive tangent correction.
    """
    owners = runtime.constraint_owners[runtime.models[0]]
    if not is_unilateral(owners[-1]):
        return columns @ _multipliers(
            runtime, jac, columns, residual, position=position
        )
    tol = 1e-11 if runtime.dtype == "float64" else 3e-5
    bilateral = sum(width(x) for x in owners if not is_unilateral(x))
    count = len(residual)
    active = np.array([float(i < bilateral) for i in range(count)], object)
    eligible = [1.0 if position else 1.0 - step(x - tol) for x in gap]
    if speed is not None:
        for i in range(bilateral, count):
            eligible[i] *= 1.0 - step(speed[i] - tol)
    for iteration in range(2 * (count - bilateral) + 2):
        reaction = _multipliers(
            runtime,
            jac * active[:, None],
            columns * active,
            residual * active,
            position=position,
        )
        delta = columns @ reaction
        slack = residual + jac @ delta
        if iteration == 2 * (count - bilateral) + 1:
            break
        largest = (
            min(tol, position_tolerance) if position_tolerance is not None else tol
        )
        pivot = np.zeros(count, object)
        for i in range(bilateral, count):
            violation = -eligible[i] * (
                active[i] * reaction[i] + (1.0 - active[i]) * slack[i]
            )
            take = step(violation - largest)
            pivot *= 1.0 - take
            pivot[i] = take
            largest += take * (violation - largest)
        active += pivot * (1.0 - 2.0 * active)
    if speed is not None:
        for i in range(bilateral, count):
            graph.invalid_derivative += (
                eligible[i]
                * (1.0 - step(reaction[i] - tol))
                * (1.0 - step(slack[i] - tol))
            )
    return delta


def _grazing(
    gap: Scalar, speed: Scalar, change: Scalar, duration: Scalar, tolerance: float
) -> Scalar:
    """Identify a double root reached before the next event.

    Args:
        gap: Initial separation.
        speed: Initial relative rate.
        change: Relative acceleration.
        duration: Time to the next event or endpoint.
        tolerance: Relative tolerance for cancellation at a double root.

    Returns:
        One if the closing speed vanishes at contact, zero otherwise.
    """
    disc = speed * speed - 2.0 * change * gap
    threshold = tolerance * speed * speed
    return (
        step(-speed)
        * (1.0 - step(-speed - change * duration))
        * (1.0 - step(disc - threshold) - step(-disc - threshold))
    )


def _arrival(
    gap: Scalar, speed: Scalar, change: Scalar, dt: Scalar
) -> tuple[Scalar, Scalar]:
    """Compute a safe root for a closing gap.

    Args:
        gap: Initial separation.
        speed: Initial relative rate.
        change: Interpolated relative acceleration.
        dt: Interval length.

    Returns:
        Crossing predicate and arrival time.
    """
    discriminant = speed * speed - 2.0 * change * gap
    valid = step(discriminant)
    root = sqrt(valid * discriminant + (1.0 - valid))
    denominator = root - speed
    positive = step(denominator)
    returning = step(speed) * step(-change)
    time = 2.0 * gap / (positive * denominator + (1.0 - positive))
    # The other form avoids cancellation for an initially separating row.
    time += returning * (
        -(speed + root) / (returning * change + (1.0 - returning)) - time
    )
    closing = returning + (1.0 - returning) * positive
    return valid * closing * (1.0 - step(time - dt)), time


def _interval(
    graph: ExpressionGraph,
    owners: tuple,
    current: tuple[np.ndarray, ...],
    initial: tuple[np.ndarray, ...] | None,
    tol: float,
) -> tuple[np.ndarray, ...]:
    """Differentiate the scalar interval projection and interior release.

    Args:
        graph: Scalar recording.
        owners: Coordinate targets and bounds.
        current: Trial state.
        initial: Initial state for an endpoint proposal.
        tol: Relative tolerance for singular roots.

    Returns:
        Projected symbolic trial state.
    """
    time, q, v, z = current
    lower = max((x.target for x in owners if x.relation != "upper"), default=-np.inf)
    upper = min((x.target for x in owners if x.relation != "lower"), default=np.inf)
    position, rate = q[0], v[0]
    for sign, bound in ((1.0, lower), (-1.0, upper)):
        if not np.isfinite(bound):
            continue
        if initial is not None and lower < upper:
            dt = time[0] - initial[0][0]
            speed = sign * initial[2][0]
            change = (sign * v[0] - speed) / dt
            gap = sign * (initial[1][0] - bound)
            graph.invalid_derivative += _grazing(gap, speed, change, dt, tol)
            hit, arrival = _arrival(gap, speed, change, dt)
            hit *= step(-speed)
            change *= step(change)
            remaining = dt - arrival
            graph.invalid_derivative += hit * (1.0 - step(remaining - tol * dt))
            position += hit * (bound + sign * 0.5 * change * remaining**2 - position)
            rate += hit * (sign * change * remaining - rate)
        outside = 1.0 - step(sign * (position - bound))
        position += outside * (bound - position)
        rate *= 1.0 - outside * step(-sign * rate)
    return time, np.array([position], object), np.array([rate], object), z


def _impact(
    runtime: ModelRuntime,
    graph: ExpressionGraph,
    params: dict,
    current: tuple[np.ndarray, ...],
    initial: tuple[np.ndarray, ...],
    response: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    num_impacts: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Differentiate each arrival time, impulse and remaining displacement.

    Args:
        runtime: Homogeneous runtime.
        graph: Operation recording.
        params: Mechanical parameters.
        current: Proposed endpoint.
        initial: Projected start state.
        response: Apply the inverse initial inertia.
        num_impacts: Maximum number of simultaneous groups in the batch.

    Returns:
        Corrected endpoint coordinates and velocities.
    """
    t0, q0, v0, _ = initial
    time, q, v, _ = current
    dt = time[0] - t0[0]
    owners = runtime.constraint_owners[runtime.models[0]]
    bilateral = sum(width(x) for x in owners if not is_unilateral(x))
    tol = 1.0e-11 if runtime.dtype == "float64" else 3.0e-5
    gap, jac, drift = _constraint_kinematics(runtime, graph, params, q0, v0, t0)
    _, end_jac, _ = _constraint_kinematics(runtime, graph, params, q, v, time)
    start = jac @ v0 + drift
    end = end_jac @ v + drift
    columns = np.stack([response(q0, v0, row) for row in jac], axis=1)
    free_acceleration = (end - start) / dt
    change = free_acceleration
    previous = np.zeros(len(v), object)
    remaining = dt
    displacement = (v0 + v) * (0.5 * dt)
    impacted = 0.0
    # Inspect the final free interval for a grazing contact as well.
    for event in range(num_impacts + 1):
        first = remaining
        hit = 0.0
        crossing = np.zeros(len(gap), object)
        for i in range(bilateral, len(gap)):
            distance = gap[i] * step(gap[i])
            crosses, arrival = _arrival(distance, start[i], change[i], remaining)
            returns = step(start[i] - tol) * step(-change[i])
            separated = step(distance - tol)
            crossing[i] = (
                crosses * step(arrival) * (separated + (1.0 - separated) * returns)
            )
            earlier = crossing[i] * (1.0 - step(arrival - first))
            first += earlier * (arrival - first)
            hit += earlier * (1.0 - hit)
        remaining -= first
        impacted += hit * (1.0 - impacted)
        graph.invalid_derivative += hit * (1.0 - step(remaining - tol * dt))
        speed = start + change * first
        for i in range(bilateral, len(gap)):
            graph.invalid_derivative += _grazing(
                gap[i], start[i], change[i], first, tol
            )
        if event == num_impacts:
            # A discrepancy in the replayed event sequence invalidates the map.
            graph.invalid_derivative += hit
            break
        gap = gap + (start + speed) * (first * 0.5)
        simultaneous = 0.0
        mask = np.ones(len(gap), object)
        residual = np.zeros(len(gap), object)
        for i in range(bilateral, len(gap)):
            eligible = hit * (1.0 - step(gap[i] - tol))
            simultaneous += eligible * crossing[i]
            mask[i] = 1.0 - eligible
            residual[i] = eligible * speed[i]
        graph.invalid_derivative += step(simultaneous - 1.0)
        jump = _correction(runtime, graph, jac, columns, residual, mask)
        start = speed + jac @ jump
        for i in range(bilateral, len(gap)):
            resting = (1.0 - mask[i]) * (1.0 - step(start[i] - tol)) * step(remaining)
            mask[i] = 1.0 - resting
            residual[i] = resting * free_acceleration[i]
        sustained = _correction(runtime, graph, jac, columns, residual, mask)
        increment = (sustained - previous) * remaining
        displacement += (jump + 0.5 * increment) * remaining
        v = v + jump + increment
        change = free_acceleration + jac @ sustained
        previous = sustained
    corrected = retract_configuration(q0, displacement, 1.0)
    return q + (corrected - q) * impacted, v
