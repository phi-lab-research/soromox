# ruff: noqa: UP018
"""Device assembly and rank aware elimination of simultaneous equations."""

from typing import Any

import warp as wp


@wp.kernel(enable_backward=False)
def coordinate_kernel(
    q: wp.array2d[Any],
    position: int,
    velocity: int,
    target: wp.float64,
    row: int,
    gap: wp.array2d[wp.float64],
    jac: wp.array3d[wp.float64],
) -> None:
    """Write one scalar row for each world.

    Args:
        q: Configuration.
        position: Configuration column.
        velocity: Tangent column.
        target: Prescribed position.
        row: Equation offset.
        gap: Position errors.
        jac: Tangent columns.

    Returns:
        None. Write device outputs in place.
    """
    w = wp.tid()
    gap[w, row] = wp.float64(q[w, position]) - target
    jac[w, row, velocity] = wp.float64(1.0)


@wp.kernel(enable_backward=False)
def closure_kernel(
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
    w = wp.tid()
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
        r = wp.transpose(a) * b
        vector = wp.float64(0.5) * wp.vec3d(
            r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]
        )
        sine = wp.length(vector)
        cosine = (wp.trace(r) - wp.float64(1.0)) * wp.float64(0.5)
        angle = wp.atan2(sine, cosine)
        if sine > wp.float64(1.0e-10):
            vector = vector * (angle / sine)
        elif cosine < wp.float64(0.0):
            vector = wp.vec3d(wp.float64(wp.nan))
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
        rate: Velocity errors.

    Returns:
        None. Write device outputs in place.
    """
    w, i = wp.tid()
    u = wp.float64(0.0)
    for j in range(v.shape[1]):
        u += jac[w, i, j] * wp.float64(v[w, j])
    rate[w, i] = u


@wp.func
def _factor_response(
    w: int,
    jac: wp.array3d[wp.float64],
    response: wp.array3d[wp.float64],
    regularization: wp.float64,
    tolerance: wp.float64,
    system: wp.array3d[wp.float64],
) -> int:
    """Factor the constraint response with optional diagonal compliance.

    Args:
        w: World index.
        jac: Physical tangent rows.
        response: Mechanical response columns.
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


@wp.kernel(enable_backward=False)
def solve_kernel(
    jac: wp.array3d[wp.float64],
    response: wp.array3d[wp.float64],
    free: wp.array2d[Any],
    error: wp.array2d[wp.float64],
    position: wp.array2d[wp.float64],
    mode: int,
    regularization: wp.float64,
    tolerance: wp.float64,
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
        jac: Constraint Jacobian.
        response: Transposed response columns.
        free: Free acceleration or velocity.
        error: Acceleration bias or position residual.
        position: Final position error for velocity projection.
        mode: Zero for dynamics, one for position, two for velocity.
        regularization: Diagonal compliance.
        tolerance: Relative numerical threshold.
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
    w = wp.tid()
    count = jac.shape[1]
    n = jac.shape[2]
    zero = wp.float64(0.0)
    codes[w] = 0
    for i in range(count):
        residual = error[w, i]
        if mode == 2:
            residual = wp.float64(0.0)
        if mode != 1:
            for k in range(n):
                residual += jac[w, i, k] * wp.float64(free[w, k])
        reaction[w, i] = -residual
    rank[w] = _factor_response(w, jac, response, regularization, tolerance, system)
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
    if regularization > zero:
        # Compliance can make duplicate rows invertible. Report the rank
        # of the physical equations using the now disposable factor storage.
        rank[w] = _factor_response(w, jac, response, zero, tolerance, system)
    num_dependent_rows[w] = count - rank[w]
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
        if mode != 2:
            check += error[w, i]
        elif not wp.isfinite(position[w, i]) or wp.abs(position[w, i]) > tolerance:
            codes[w] = 3
        scale = wp.float64(1.0) + wp.abs(check)
        for k in range(n):
            entry = jac[w, i, k] * wp.float64(out[w, k])
            scale += wp.abs(entry)
            check += entry
        if not wp.isfinite(check) or wp.abs(check) > tolerance * scale:
            codes[w] = 3
