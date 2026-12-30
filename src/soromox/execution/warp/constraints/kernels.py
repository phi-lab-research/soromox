# ruff: noqa: UP018
"""Device assembly and rank aware elimination of simultaneous equations."""

from typing import Any

import warp as wp

from ..math.lie_algebra import so3


@wp.kernel(enable_backward=False)
def coordinate_kernel(
    first_world: int,
    q: wp.array2d[Any],
    position: int,
    velocity: int,
    sign: int,
    target: wp.float64,
    row: int,
    gap: wp.array2d[wp.float64],
    jac: wp.array3d[wp.float64],
) -> None:
    """Write one scalar row for each world.

    Args:
        first_world: First row assigned to this launch.
        q: Configuration.
        position: Configuration column.
        velocity: Tangent column.
        sign: Orientation of the admissible half space.
        target: Prescribed position.
        row: Equation offset.
        gap: Position errors.
        jac: Tangent columns.

    Returns:
        None. Write device outputs in place.
    """
    w = first_world + wp.tid()
    gap[w, row] = wp.float64(sign) * (wp.float64(q[w, position]) - target)
    jac[w, row, velocity] = wp.float64(sign)


@wp.kernel(enable_backward=False)
def closure_kernel(
    first_world: int,
    first: wp.array3d[Any],
    second: wp.array3d[Any],
    left: wp.array3d[Any],
    right: wp.array3d[Any],
    va: wp.array2d[wp.float64],
    vb: wp.array2d[wp.float64],
    ba: wp.array2d[wp.float64],
    bb: wp.array2d[wp.float64],
    bias: wp.array2d[wp.float64],
    weld: bool,
    row: int,
    gap: wp.array2d[wp.float64],
    jac: wp.array3d[wp.float64],
) -> None:
    """Assemble world translation and first frame rotation equations.

    Args:
        first_world: First row assigned to this launch.
        first: First frame poses.
        second: Second frame poses.
        left: First frame Jacobians.
        right: Second frame Jacobians.
        va: First frame velocity.
        vb: Second frame velocity.
        ba: First convective acceleration.
        bb: Second convective acceleration.
        bias: Acceleration bias of the closure.
        weld: Include rotation rows.
        row: Equation offset.
        gap: Position errors.
        jac: Tangent columns.

    Returns:
        None. Write device outputs in place.
    """
    w = first_world + wp.tid()
    a = wp.mat33d()
    b = wp.mat33d()
    for i in range(3):
        bias[w, row + i] = bb[w, i + 3] - ba[w, i + 3]
        gap[w, row + i] = wp.float64(second[w, i, 3]) - wp.float64(first[w, i, 3])
        for k in range(jac.shape[2]):
            jac[w, row + i, k] = wp.float64(right[w, 3 + i, k]) - wp.float64(
                left[w, 3 + i, k]
            )
        for j in range(3):
            a[i, j] = wp.float64(first[w, i, j])
            b[i, j] = wp.float64(second[w, i, j])
    if weld:
        vector = so3.log(wp.transpose(a) * b)
        angle = wp.length(vector)
        # Inverse left Jacobian of log(A.T B) and its directional derivative.
        squared = angle * angle
        coefficient = wp.float64(1.0 / 12.0) + squared * (
            wp.float64(1.0 / 720.0) + squared / wp.float64(30240.0)
        )
        derivative = wp.float64(1.0 / 360.0) + squared / wp.float64(7560.0)
        if angle > wp.float64(0.01):
            cot = wp.float64(1.0) / wp.tan(wp.float64(0.5) * angle)
            coefficient = (wp.float64(1.0) - wp.float64(0.5) * angle * cot) / squared
            derivative = (
                (
                    wp.float64(0.25) * (wp.float64(1.0) + cot * cot)
                    - wp.float64(0.5) * cot / angle
                )
                - wp.float64(2.0) * coefficient
            ) / squared
        base = wp.vec3d()
        relative = wp.vec3d()
        acceleration = wp.vec3d()
        for i in range(3):
            base[i] = va[w, i]
            relative[i] = vb[w, i] - base[i]
            acceleration[i] = bb[w, i] - ba[w, i]
        speed = wp.transpose(a) * relative
        rate = wp.transpose(a) * (acceleration - wp.cross(base, relative))
        bracket = wp.cross(vector, speed)
        rotation_rate = (
            speed - wp.float64(0.5) * bracket + coefficient * wp.cross(vector, bracket)
        )
        bracket_rate = wp.cross(rotation_rate, speed) + wp.cross(vector, rate)
        rotation_bias = (
            rate
            - wp.float64(0.5) * bracket_rate
            + coefficient
            * (wp.cross(rotation_rate, bracket) + wp.cross(vector, bracket_rate))
            + derivative * wp.dot(vector, rotation_rate) * wp.cross(vector, bracket)
        )
        for i in range(3):
            gap[w, row + 3 + i] = vector[i]
            bias[w, row + 3 + i] = rotation_bias[i]
        for k in range(jac.shape[2]):
            omega = wp.vec3d()
            for i in range(3):
                omega[i] = wp.float64(right[w, i, k]) - wp.float64(left[w, i, k])
            omega = wp.transpose(a) * omega
            cross = wp.cross(vector, omega)
            column = (
                omega - wp.float64(0.5) * cross + coefficient * wp.cross(vector, cross)
            )
            for i in range(3):
                jac[w, row + 3 + i, k] = column[i]


@wp.kernel(enable_backward=False)
def rates_kernel(
    jac: wp.array3d[wp.float64],
    v: wp.array2d[Any],
    rate: wp.array2d[wp.float64],
) -> None:
    """Apply tangent rows to the velocity.

    Args:
        jac: Tangent rows.
        v: Velocity.
        rate: Prescribed gap rates updated with mechanical motion.

    Returns:
        None. Write device outputs in place.
    """
    w, i = wp.tid()
    u = wp.float64(0.0)
    for j in range(v.shape[1]):
        u += jac[w, i, j] * wp.float64(v[w, j])
    rate[w, i] += u


@wp.func
def _factor_response(
    w: int,
    jac: wp.array3d[wp.float64],
    response: wp.array3d[wp.float64],
    active: wp.array2d[int],
    regularization: wp.float64,
    tolerance: wp.float64,
    system: wp.array3d[wp.float64],
) -> int:
    """Factor the constraint response with optional diagonal compliance.

    Args:
        w: World index.
        jac: Physical tangent rows.
        response: Mechanical response columns.
        active: Binding rows for each world.
        regularization: Diagonal compliance.
        tolerance: Relative threshold for an unregularized pivot.
        system: In place LDL factors.

    Returns:
        Number of independent pivots of the factored system.
    """
    rank = int(0)
    zero = wp.float64(0.0)
    n = jac.shape[2]
    for i in range(jac.shape[1]):
        for j in range(i + 1):
            value = wp.float64(0.0)
            for k in range(n):
                value += jac[w, i, k] * response[w, j, k]
            if active[w, i] == 0 or active[w, j] == 0:
                value = wp.float64(0.0)
            initial = value
            for k in range(j):
                value -= system[w, i, k] * system[w, j, k] * system[w, k, k]
            if i == j:
                if regularization > zero or value > tolerance * wp.abs(initial):
                    rank += 1
                else:
                    value = wp.float64(0.0)
                system[w, i, i] = value + regularization
            else:
                factor = wp.float64(0.0)
                if system[w, j, j] > zero:
                    factor = value / system[w, j, j]
                system[w, i, j] = factor
    return rank


@wp.func
def _fit_position_rows(
    w: int,
    system: wp.array3d[wp.float64],
    reaction: wp.array2d[wp.float64],
) -> None:
    """Fit inconsistent linearized gaps to the range of the tangent map.

    Args:
        w: Local world.
        system: Lower LDL factors with a spare column for diagonal scratch.
        reaction: Negated residuals, replaced by reduced right hand sides.

    Returns:
        None. Store the least squares solution for the independent columns
        of L. The upper triangle holds the Cholesky factor of their Gram
        matrix. The subsequent diagonal and transpose solves are unchanged.
    """
    count = reaction.shape[1]
    zero = wp.float64(0.0)
    for i in range(count):
        if system[w, i, i] > zero:
            # Future entries of the right hand side still hold the raw gaps.
            for k in range(i + 1, count):
                reaction[w, i] += system[w, k, i] * reaction[w, k]
            for j in range(i + 1):
                if system[w, j, j] > zero:
                    value = wp.float64(1.0)
                    if j != i:
                        value = system[w, i, j]
                    for k in range(i + 1, count):
                        value += system[w, k, i] * system[w, k, j]
                    for k in range(j):
                        if system[w, k, k] > zero:
                            value -= system[w, k, i] * system[w, k, j]
                    if i == j:
                        system[w, i, count] = wp.sqrt(value)
                        reaction[w, i] /= system[w, i, count]
                    else:
                        system[w, j, i] = value / system[w, j, count]
                        reaction[w, i] -= system[w, j, i] * reaction[w, j]
    for index in range(count):
        i = count - 1 - index
        if system[w, i, i] > zero:
            for j in range(i + 1, count):
                if system[w, j, j] > zero:
                    reaction[w, i] -= system[w, i, j] * reaction[w, j]
            reaction[w, i] /= system[w, i, count]


@wp.func
def _solve_world(
    w: int,
    jac: wp.array3d[wp.float64],
    response: wp.array3d[wp.float64],
    free: wp.array2d[Any],
    error: wp.array2d[wp.float64],
    position: wp.array2d[wp.float64],
    speed: wp.array2d[wp.float64],
    bilateral: int,
    active: wp.array2d[int],
    mode: int,
    regularization: wp.float64,
    tolerance: wp.float64,
    position_tolerance: wp.float64,
    system: wp.array3d[wp.float64],
    reaction: wp.array2d[wp.float64],
    force: wp.array2d[wp.float64],
    rank: wp.array[int],
    num_dependent_rows: wp.array[int],
    codes: wp.array[int],
    out: wp.array2d[Any],
) -> None:
    """Eliminate independent rows and check all original residuals.

    Args:
        w: World index.
        jac: Constraint Jacobian.
        response: Transposed response columns.
        free: Free acceleration or velocity.
        error: Acceleration bias or position residual.
        position: Final position error for velocity projection.
        speed: Relative speeds for acceleration eligibility.
        bilateral: Leading equality row count.
        active: Current active rows.
        mode: Zero for dynamics, one for position, two for velocity, three for impact.
        regularization: Diagonal compliance.
        tolerance: Relative numerical threshold.
        position_tolerance: Maximum final position violation.
        system: Symmetric elimination workspace.
        reaction: Row multipliers.
        force: Generalized reaction.
        rank: Independent equation count.
        num_dependent_rows: Active rows left after subtracting the physical rank.
        codes: Per-world numerical failures.
        out: Corrected acceleration, displacement or velocity.

    Returns:
        None. Write device outputs in place.
    """
    count = jac.shape[1]
    n = jac.shape[2]
    zero = wp.float64(0.0)
    for i in range(count):
        active[w, i] = int(i < bilateral)
    if bilateral == 0 and mode != 1:
        separated = bool(True)
        for i in range(count):
            if not (position[w, i] > tolerance):
                separated = False
        if separated:
            for k in range(n):
                out[w, k] = free[w, k]
                force[w, k] = zero
            for i in range(count):
                reaction[w, i] = zero
            rank[w] = 0
            num_dependent_rows[w] = 0
            codes[w] = 0
            return
    for _iteration in range(2 * (count - bilateral) + 2):
        rank[w] = 0
        codes[w] = 0
        for i in range(count):
            residual = error[w, i]
            if mode != 1:
                for k in range(n):
                    residual += jac[w, i, k] * wp.float64(free[w, k])
            if active[w, i] == 0:
                residual = wp.float64(0.0)
            reaction[w, i] = -residual
        rank[w] = _factor_response(
            w, jac, response, active, regularization, tolerance, system
        )
        if mode == 1 and rank[w] < count:
            _fit_position_rows(w, system, reaction)
        else:
            for i in range(count):
                for j in range(i):
                    reaction[w, i] -= system[w, i, j] * reaction[w, j]
        for index in range(count):
            i = count - 1 - index
            value = wp.float64(0.0)
            if system[w, i, i] > zero:
                value = reaction[w, i] / system[w, i, i]
                for j in range(i + 1, count):
                    value -= system[w, j, i] * reaction[w, j]
            reaction[w, i] = value
        pivot = int(-1)
        largest = wp.min(position_tolerance, tolerance) if mode == 1 else tolerance
        for i in range(bilateral, count):
            eligible = mode == 1 or (
                position[w, i] <= tolerance and (mode != 0 or speed[w, i] <= tolerance)
            )
            if eligible:
                violation = -reaction[w, i]
                if active[w, i] == 0:
                    violation = -error[w, i]
                    for k in range(n):
                        component = wp.float64(0.0)
                        if mode != 1:
                            component += wp.float64(free[w, k])
                        for j in range(count):
                            component += response[w, j, k] * reaction[w, j]
                        violation -= jac[w, i, k] * component
                if violation > largest:
                    largest = violation
                    pivot = i
        if pivot < 0:
            break
        active[w, pivot] = 1 - active[w, pivot]
        codes[w] = 3
    if regularization > zero:
        # Compliance can make duplicate rows invertible. Report the rank
        # of the physical equations using the now disposable factor storage.
        rank[w] = _factor_response(w, jac, response, active, zero, tolerance, system)
    rows = int(0)
    for i in range(count):
        rows += active[w, i]
    num_dependent_rows[w] = rows - rank[w]
    for k in range(n):
        corrected = wp.float64(0.0)
        if mode != 1:
            corrected = wp.float64(free[w, k])
        applied = wp.float64(0.0)
        for i in range(count):
            corrected += response[w, i, k] * reaction[w, i]
            applied += jac[w, i, k] * reaction[w, i]
        out[w, k] = type(free[w, k])(corrected)
        force[w, k] = applied
    for i in range(count):
        check = regularization * reaction[w, i]
        check += error[w, i]
        if mode == 2 and (
            not wp.isfinite(position[w, i])
            or position[w, i] < -position_tolerance
            or (i < bilateral and position[w, i] > position_tolerance)
        ):
            codes[w] = 3
        if active[w, i] == 0:
            continue
        scale = wp.float64(1.0) + wp.abs(check)
        for k in range(n):
            entry = jac[w, i, k] * wp.float64(out[w, k])
            scale += wp.abs(entry)
            check += entry
        if not wp.isfinite(check) or wp.abs(check) > tolerance * scale:
            codes[w] = 3


@wp.kernel(enable_backward=False)
def solve_kernel(
    first_world: int,
    jac: wp.array3d[wp.float64],
    response: wp.array3d[wp.float64],
    free: wp.array2d[Any],
    error: wp.array2d[wp.float64],
    position: wp.array2d[wp.float64],
    speed: wp.array2d[wp.float64],
    bilateral: int,
    active: wp.array2d[int],
    mode: int,
    regularization: wp.float64,
    tolerance: wp.float64,
    position_tolerance: wp.float64,
    system: wp.array3d[wp.float64],
    reaction: wp.array2d[wp.float64],
    force: wp.array2d[wp.float64],
    rank: wp.array[int],
    num_dependent_rows: wp.array[int],
    codes: wp.array[int],
    out: wp.array2d[Any],
) -> None:
    """Eliminate independent rows and check all original residuals.

    Args:
        first_world: First row assigned to this launch.
        jac: Constraint Jacobian.
        response: Transposed response columns.
        free: Free acceleration or velocity.
        error: Acceleration bias or position residual.
        position: Final position error for velocity projection.
        speed: Relative speeds for acceleration eligibility.
        bilateral: Leading equality row count.
        active: Current active rows.
        mode: Zero for dynamics, one for position, two for velocity, three for impact.
        regularization: Diagonal compliance.
        tolerance: Relative numerical threshold.
        position_tolerance: Maximum final position violation.
        system: Symmetric elimination workspace.
        reaction: Row multipliers.
        force: Generalized reaction.
        rank: Independent equation count.
        num_dependent_rows: Active rows left after subtracting the physical rank.
        codes: Per-world numerical failures.
        out: Corrected acceleration, displacement or velocity.

    Returns:
        None. Write device outputs in place.
    """
    _solve_world(
        first_world + wp.tid(),
        jac,
        response,
        free,
        error,
        position,
        speed,
        bilateral,
        active,
        mode,
        regularization,
        tolerance,
        position_tolerance,
        system,
        reaction,
        force,
        rank,
        num_dependent_rows,
        codes,
        out,
    )


@wp.kernel(enable_backward=False)
def transmission_kernel(
    first_world: int,
    values: wp.array2d[Any],
    matrix: wp.array3d[Any],
    acceleration_bias: wp.array2d[wp.float64],
    bias: wp.array2d[wp.float64],
    index: int,
    target: wp.float64,
    sign: int,
    row: int,
    gap: wp.array2d[wp.float64],
    jac: wp.array3d[wp.float64],
) -> None:
    """Insert one transmission coordinate in signed gap convention.

    Args:
        first_world: First row assigned to this launch.
        values: Transmission coordinates.
        matrix: Generalized effort projection.
        acceleration_bias: Optional signed convective acceleration per channel.
        bias: Physical row acceleration errors.
        index: Effort column.
        target: Prescribed coordinate.
        sign: Orientation of the bound.
        row: Equation index.
        gap: Position errors.
        jac: Tangent columns.

    Returns:
        None. Write the selected row.
    """
    w = first_world + wp.tid()
    if acceleration_bias.shape[0] > 0:
        bias[w, row] = wp.float64(sign) * acceleration_bias[w, index]
    gap[w, row] = wp.float64(sign) * (wp.float64(values[w, index]) - target)
    for j in range(matrix.shape[1]):
        jac[w, row, j] = wp.float64(sign) * wp.float64(matrix[w, j, index])


@wp.kernel(enable_backward=False)
def contact_kernel(
    first_world: int,
    pose: wp.array3d[Any],
    columns: wp.array3d[Any],
    acceleration: wp.array2d[wp.float64],
    bias: wp.array2d[wp.float64],
    normal: wp.vec3d,
    offset: wp.float64,
    time: wp.array2d[Any],
    normal_speed: wp.float64,
    drift: wp.array2d[wp.float64],
    row: int,
    gap: wp.array2d[wp.float64],
    jac: wp.array3d[wp.float64],
) -> None:
    """Project the point velocity onto a supplied plane normal.

    Args:
        first_world: First row assigned to this launch.
        pose: Point frame pose.
        columns: Frame Jacobian.
        acceleration: Point frame convective acceleration.
        bias: Acceleration bias per constraint.
        normal: Outward world normal.
        offset: Plane offset at time zero.
        time: Current time of each world.
        normal_speed: Speed along the plane normal.
        drift: Prescribed contribution to the gap rate.
        row: Equation index.
        gap: Signed distances.
        jac: Normal velocity columns.

    Returns:
        None. Write the contact equation.
    """
    w = first_world + wp.tid()
    distance = -offset - normal_speed * wp.float64(time[w, 0])
    drift[w, row] = -normal_speed
    for i in range(3):
        bias[w, row] += normal[i] * acceleration[w, i + 3]
        distance += normal[i] * wp.float64(pose[w, i, 3])
        for j in range(jac.shape[2]):
            jac[w, row, j] += normal[i] * wp.float64(columns[w, 3 + i, j])
    gap[w, row] = distance


@wp.kernel
def product_kernel(
    matrix: wp.array3d[wp.float64],
    vector: wp.array2d[Any],
    result: wp.array2d[wp.float64],
) -> None:
    """Apply independent Jacobian rows on device.

    Args:
        matrix: Original or transposed row view.
        vector: World specific or shared vector.
        result: Native row products.

    Returns:
        None. Write one component per thread.
    """
    w, i = wp.tid()
    dot = wp.float64(0.0)
    for j in range(matrix.shape[2]):
        dot += matrix[w, i, j] * wp.float64(vector[w % vector.shape[0], j])
    result[w, i] = dot


@wp.kernel(enable_backward=False)
def project_interval_kernel(
    q: wp.array2d[Any],
    v: wp.array2d[Any],
    time: wp.array2d[Any],
    q0: wp.array2d[Any],
    v0: wp.array2d[Any],
    time0: wp.array2d[Any],
    lower: wp.float64,
    upper: wp.float64,
    out_q: wp.array2d[Any],
    out_v: wp.array2d[Any],
    codes: wp.array[int],
) -> None:
    """Locate a scalar impact with a linear velocity interpolant.

    Args:
        q: Proposed configuration.
        v: Proposed velocity.
        time: Trial time.
        q0: Accepted configuration.
        v0: Accepted velocity.
        time0: Start time, equal to trial time for a stage.
        lower: Minimum admissible coordinate.
        upper: Maximum admissible coordinate.
        out_q: Projected configuration.
        out_v: Projected velocity.
        codes: Per world diagnostics.

    Returns:
        None. Store the endpoint after an inelastic impact and possible release.
    """
    w = wp.tid()
    position = wp.float64(q[w, 0])
    velocity = wp.float64(v[w, 0])
    start = wp.float64(q0[w, 0])
    rate = wp.float64(v0[w, 0])
    dt = wp.float64(time[w, 0] - time0[w, 0])
    if dt > wp.float64(0.0) and rate != wp.float64(0.0) and lower < upper:
        sign = wp.where(rate > wp.float64(0.0), wp.float64(1.0), wp.float64(-1.0))
        gap = wp.where(rate > wp.float64(0.0), upper - start, start - lower)
        acceleration = sign * (rate - velocity) / dt
        if wp.isfinite(gap):
            discriminant = rate * rate - wp.float64(2.0) * acceleration * gap
            if discriminant > wp.float64(0.0):
                arrival = wp.float64(2.0) * gap / (wp.abs(rate) + wp.sqrt(discriminant))
                if arrival <= dt:
                    velocity = (
                        -sign * wp.max(acceleration, wp.float64(0.0)) * (dt - arrival)
                    )
                    position = (
                        start + sign * gap + wp.float64(0.5) * velocity * (dt - arrival)
                    )
    if (position <= lower and velocity < wp.float64(0.0)) or (
        position >= upper and velocity > wp.float64(0.0)
    ):
        velocity = wp.float64(0.0)
    out_q[w, 0] = type(q[w, 0])(wp.clamp(position, lower, upper))
    out_v[w, 0] = type(v[w, 0])(velocity)
    codes[w] = wp.where(
        lower <= upper and wp.isfinite(q[w, 0]) and wp.isfinite(v[w, 0]), 0, 3
    )


@wp.kernel(enable_backward=False)
def freeze_reactions_kernel(
    gap: wp.array2d[wp.float64],
    speed: wp.array2d[wp.float64],
    bias: wp.array2d[wp.float64],
    acceleration: wp.array2d[Any],
    reaction: wp.array2d[wp.float64],
    bilateral: int,
    tolerance: wp.float64,
    jac: wp.array3d[wp.float64],
    response: wp.array3d[wp.float64],
    codes: wp.array[int],
) -> None:
    """Remove released rows and report ambiguous force derivatives.

    Args:
        gap: Signed distances.
        speed: Relative normal velocities.
        bias: Convective accelerations.
        acceleration: Constrained accelerations.
        reaction: Primal multipliers.
        bilateral: Number of permanent rows.
        tolerance: Active set tolerance.
        jac: Private tangent matrix.
        response: Private inverse inertia responses.
        codes: Derivative diagnostics.

    Returns:
        None. Zero released rows in both retained arrays.
    """
    w = wp.tid()
    codes[w] = 0
    for i in range(bilateral, gap.shape[1]):
        if reaction[w, i] <= tolerance:
            if gap[w, i] <= tolerance and speed[w, i] <= tolerance:
                slack = bias[w, i]
                for j in range(jac.shape[2]):
                    slack += jac[w, i, j] * wp.float64(acceleration[w, j])
                if slack <= tolerance:
                    codes[w] = 5
            for j in range(jac.shape[2]):
                jac[w, i, j] = wp.float64(0.0)
                response[w, i, j] = wp.float64(0.0)


@wp.func
def _closing_time(
    gap: wp.float64, rate: wp.float64, acceleration: wp.float64, tolerance: wp.float64
) -> wp.float64:
    """Find the positive closing root of a quadratic gap.

    Args:
        gap: Current signed distance.
        rate: Relative normal velocity.
        acceleration: Interpolated relative acceleration.
        tolerance: Gap tolerance.

    Returns:
        Time to impact or a negative sentinel for no crossing.
    """
    zero = wp.float64(0.0)
    if gap > tolerance or (rate > tolerance and acceleration < zero):
        distance = wp.max(gap, zero)
        disc = rate * rate - wp.float64(2.0) * acceleration * distance
        if disc > zero:
            root = wp.sqrt(disc)
            if rate > zero and acceleration < zero:
                return -(rate + root) / acceleration
            if root > rate:
                return wp.float64(2.0) * distance / (root - rate)
    return wp.float64(-1.0)


@wp.kernel(enable_backward=False)
def resolve_impacts_kernel(
    time0: wp.array2d[Any],
    time1: wp.array2d[Any],
    initial_v: wp.array2d[Any],
    trial_v: wp.array2d[Any],
    gap: wp.array2d[wp.float64],
    speed: wp.array2d[wp.float64],
    end_speed: wp.array2d[wp.float64],
    free_acceleration: wp.array2d[wp.float64],
    sustained_acceleration: wp.array2d[wp.float64],
    jac: wp.array3d[wp.float64],
    response: wp.array3d[wp.float64],
    bilateral: int,
    tolerance: wp.float64,
    system: wp.array3d[wp.float64],
    active: wp.array2d[int],
    mask: wp.array2d[wp.float64],
    incident: wp.array2d[wp.float64],
    reaction: wp.array2d[wp.float64],
    force: wp.array2d[wp.float64],
    rank: wp.array[int],
    dependent: wp.array[int],
    codes: wp.array[int],
    zero_load: wp.array2d[Any],
    jump: wp.array2d[Any],
    velocity: wp.array2d[Any],
    displacement: wp.array2d[Any],
    impact_counts: wp.array[int],
) -> None:
    """March each world from one simultaneous impulse to the next.

    Args:
        time0: Accepted start time.
        time1: Proposed end time.
        initial_v: Initial generalized velocity.
        trial_v: Proposed generalized velocity.
        gap: Signed distances updated at each event.
        speed: Relative normal speeds updated after each impulse.
        end_speed: Endpoint speeds converted to relative accelerations.
        free_acceleration: Interpolated row accelerations before new events.
        sustained_acceleration: Previous reaction contribution in generalized coordinates.
        jac: Initial constraint directions.
        response: Inverse inertia applied to each row.
        bilateral: Number of permanent rows.
        tolerance: Gap tolerance for coincident events.
        system: Elimination scratch shared by all events.
        active: Active row flags.
        mask: Eligibility gaps for the impulse solve.
        incident: Closing velocities.
        reaction: Impulse multipliers.
        force: Generalized impulse scratch.
        rank: Independent row count.
        dependent: Dependent row count.
        codes: Per-world diagnostics for failed solves or stalled time advancement.
        zero_load: Zero free velocity for the jump solve.
        jump: Change in generalized velocity.
        velocity: Corrected endpoint velocity.
        displacement: Integrated tangent motion from the start.
        impact_counts: Number of distinct impact times per world.

    Returns:
        None. Write the corrected motion and event diagnostics.
    """
    w = wp.tid()
    zero = wp.float64(0.0)
    half = wp.float64(0.5)
    dt = wp.float64(time1[w, 0] - time0[w, 0])
    rows = gap.shape[1]
    dofs = jac.shape[2]
    impact_counts[w] = 0
    codes[w] = 0
    for k in range(dofs):
        sustained_acceleration[w, k] = zero
        velocity[w, k] = trial_v[w, k]
        displacement[w, k] = type(trial_v[w, k])(zero)
    if dt <= zero:
        return
    for i in range(bilateral, rows):
        end_speed[w, i] = (end_speed[w, i] - speed[w, i]) / dt
        free_acceleration[w, i] = end_speed[w, i]
    remaining = dt
    while remaining > zero:
        first = remaining
        found = bool(False)
        for i in range(bilateral, rows):
            arrival = _closing_time(gap[w, i], speed[w, i], end_speed[w, i], tolerance)
            if arrival > zero and arrival <= first:
                first = arrival
                found = True
        if not found:
            break
        if remaining - first >= remaining:
            codes[w] = 3
            return
        remaining -= first
        for i in range(rows):
            mask[w, i] = wp.float64(1.0)
            incident[w, i] = zero
            if i >= bilateral:
                before = speed[w, i]
                speed[w, i] += first * end_speed[w, i]
                gap[w, i] += half * first * (before + speed[w, i])
                if gap[w, i] <= tolerance:
                    mask[w, i] = zero
                    incident[w, i] = speed[w, i]
        _solve_world(
            w,
            jac,
            response,
            zero_load,
            incident,
            mask,
            mask,
            bilateral,
            active,
            3,
            zero,
            tolerance,
            tolerance,
            system,
            reaction,
            force,
            rank,
            dependent,
            codes,
            jump,
        )
        if codes[w] != 0:
            return
        for k in range(dofs):
            change = wp.float64(jump[w, k])
            motion = wp.float64(displacement[w, k])
            if impact_counts[w] == 0:
                motion = (
                    half
                    * dt
                    * (wp.float64(initial_v[w, k]) + wp.float64(trial_v[w, k]))
                )
            displacement[w, k] = type(trial_v[w, k])(motion + remaining * change)
            velocity[w, k] += jump[w, k]
        impact_counts[w] += 1
        for i in range(bilateral, rows):
            for k in range(dofs):
                speed[w, i] += jac[w, i, k] * wp.float64(jump[w, k])
        if remaining <= zero:
            break
        # Keep only binding stops after the impulse. Reuse the response and
        # scratch for the acceleration solve, including bilateral reactions.
        for i in range(bilateral, rows):
            incident[w, i] = zero
            if gap[w, i] <= tolerance and speed[w, i] <= tolerance:
                incident[w, i] = free_acceleration[w, i]
                mask[w, i] = zero
            else:
                mask[w, i] = wp.float64(1.0)
        _solve_world(
            w,
            jac,
            response,
            zero_load,
            incident,
            mask,
            mask,
            bilateral,
            active,
            3,
            zero,
            tolerance,
            tolerance,
            system,
            reaction,
            force,
            rank,
            dependent,
            codes,
            jump,
        )
        if codes[w] != 0:
            return
        for k in range(dofs):
            increment = (
                wp.float64(jump[w, k]) - sustained_acceleration[w, k]
            ) * remaining
            sustained_acceleration[w, k] = wp.float64(jump[w, k])
            velocity[w, k] += type(trial_v[w, k])(increment)
            displacement[w, k] += type(trial_v[w, k])(half * increment * remaining)
        for i in range(bilateral, rows):
            end_speed[w, i] = free_acceleration[w, i]
            for k in range(dofs):
                end_speed[w, i] += jac[w, i, k] * sustained_acceleration[w, k]


@wp.kernel
def impact_base_kernel(
    initial: wp.array2d[Any],
    trial: wp.array2d[Any],
    impact_counts: wp.array[int],
    base: wp.array2d[Any],
) -> None:
    """Select the configuration for tangent retraction.

    Args:
        initial: Accepted configuration.
        trial: Proposed configuration for worlds without impacts.
        impact_counts: Number of distinct impact times per world.
        base: Retraction origins.

    Returns:
        None. Write the starting pose for each world.
    """
    w, j = wp.tid()
    base[w, j] = wp.where(impact_counts[w] != 0, initial[w, j], trial[w, j])
