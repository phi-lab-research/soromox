# ruff: noqa: UP018
"""Device operations for feedback and effort allocation on Warp."""

from typing import Any

import warp as wp

from ..runtime import ModelRuntime
from ..status import OPERATION_IDS, Status, StatusCode

zeros = wp.zeros_like


@wp.kernel
def _add_kernel(
    a: wp.array2d[Any], b: wp.array2d[Any], scale: wp.float64, result: wp.array2d[Any]
) -> None:
    """Combine two vectors in each world.

    Args:
        a: First vector.
        b: Second vector.
        scale: Multiplier.
        result: Output buffer.

    Returns:
        None. Write the sum.
    """
    w, j = wp.tid()
    result[w, j] = a[w, j] + type(a[w, j])(scale) * b[w, j]


def add(a: wp.array, b: wp.array, scale: float = 1.0) -> wp.array:
    """Combine two force or error vectors.

    Args:
        a: First vector.
        b: Second vector.
        scale: Multiplier for the second vector.

    Returns:
        A vector per world.
    """
    out = wp.empty_like(a)
    wp.launch(
        _add_kernel,
        dim=a.shape,
        inputs=[a, b, wp.float64(scale)],
        outputs=[out],
        device=a.device,
    )
    return out


@wp.kernel
def _pd_kernel(
    kp: wp.array2d[Any],
    kd: wp.array2d[Any],
    error: wp.array2d[Any],
    desired: wp.array2d[Any],
    measured: wp.array2d[Any],
    out: wp.array2d[Any],
) -> None:
    """Compute proportional and derivative action.

    Args:
        kp: Position gains.
        kd: Velocity gains.
        error: Position error.
        desired: Reference rates.
        measured: Measured rates.
        out: Destination.

    Returns:
        None. Store a component per lane.
    """
    w, j = wp.tid()
    out[w, j] = kp[w, j] * error[w, j] + kd[w, j] * (desired[w, j] - measured[w, j])


def pd(
    kp: wp.array, kd: wp.array, error: wp.array, desired: wp.array, measured: wp.array
) -> wp.array:
    """Apply a diagonal feedback law.

    Args:
        kp: Proportional gains.
        kd: Derivative gains.
        error: Position error.
        desired: Reference rate.
        measured: Observed rate.

    Returns:
        Feedback in the selected coordinates.
    """
    out = wp.empty_like(error)
    wp.launch(
        _pd_kernel,
        dim=out.shape,
        inputs=[kp, kd, error, desired, measured],
        outputs=[out],
        device=out.device,
    )
    return out


@wp.kernel
def _translation_kernel(pose: wp.array3d[Any], out: wp.array2d[Any]) -> None:
    """Read translations from homogeneous transforms.

    Args:
        pose: World transforms.
        out: Coordinate buffer.

    Returns:
        None. Write one coordinate per lane.
    """
    w, j = wp.tid()
    out[w, j] = pose[w, j, 3]


def translation(pose: wp.array) -> wp.array:
    """Read frame origins.

    Args:
        pose: World transforms.

    Returns:
        Cartesian positions in meters.
    """
    out = wp.empty((pose.shape[0], 3), dtype=pose.dtype, device=pose.device)
    wp.launch(
        _translation_kernel,
        dim=out.shape,
        inputs=[pose],
        outputs=[out],
        device=out.device,
    )
    return out


@wp.kernel
def _product_kernel(
    matrix: wp.array3d[Any],
    vector: wp.array2d[Any],
    start: int,
    transpose: bool,
    out: wp.array2d[Any],
) -> None:
    """Contract one matrix row or column per lane.

    Args:
        matrix: World matrices.
        vector: Input vectors.
        start: Row offset.
        transpose: Select columns.
        out: Product buffer.

    Returns:
        None. Store one output component.
    """
    w, i = wp.tid()
    total = wp.float64(0.0)
    for j in range(vector.shape[1]):
        if transpose:
            total += wp.float64(matrix[w, start + j, i]) * wp.float64(vector[w, j])
        else:
            total += wp.float64(matrix[w, start + i, j]) * wp.float64(vector[w, j])
    out[w, i] = type(vector[w, 0])(total)


def product(
    matrix: wp.array, vector: wp.array, *, linear: bool = False, transpose: bool = False
) -> wp.array:
    """Apply a mechanical matrix.

    Args:
        matrix: Matrix per world.
        vector: Input direction.
        linear: Select translation rows.
        transpose: Apply the transpose.

    Returns:
        Batched products.
    """
    start = 3 if linear else 0
    size = matrix.shape[2] if transpose else matrix.shape[1] - start
    out = wp.empty((matrix.shape[0], size), dtype=matrix.dtype, device=matrix.device)
    wp.launch(
        _product_kernel,
        dim=out.shape,
        inputs=[matrix, vector, start, transpose],
        outputs=[out],
        device=matrix.device,
    )
    return out


@wp.kernel
def _allocate_kernel(
    matrix: wp.array3d[Any],
    force: wp.array2d[Any],
    work: wp.array3d[wp.float64],
    out: wp.array2d[Any],
    codes: wp.array[int],
) -> None:
    """Solve the general square effort map with partial row pivoting.

    Args:
        matrix: Signed actuation matrix.
        force: Generalized force.
        work: Private augmented matrices.
        out: Efforts in transmission order.
        codes: Per-world diagnostics.

    Returns:
        None. Zero every failed row.
    """
    w = wp.tid()
    n = force.shape[1]
    code = int(0)
    for i in range(n):
        work[w, i, n] = wp.float64(force[w, i])
        if not wp.isfinite(work[w, i, n]):
            code = wp.static(int(StatusCode.INVALID_INPUT))
        for j in range(n):
            work[w, i, j] = wp.float64(matrix[w, i, j])
    for k in range(n):
        pivot = int(k)
        for i in range(k + 1, n):
            if wp.abs(work[w, i, k]) > wp.abs(work[w, pivot, k]):
                pivot = i
        if code != 0:
            break
        if work[w, pivot, k] == wp.float64(0.0) or not wp.isfinite(work[w, pivot, k]):
            code = wp.static(int(StatusCode.SINGULAR))
            break
        if pivot != k:
            for j in range(k, n + 1):
                tmp = work[w, k, j]
                work[w, k, j] = work[w, pivot, j]
                work[w, pivot, j] = tmp
        for i in range(k + 1, n):
            ratio = work[w, i, k] / work[w, k, k]
            for j in range(k + 1, n + 1):
                work[w, i, j] -= ratio * work[w, k, j]
    if code == 0:
        for k in range(n):
            i = n - 1 - k
            total = work[w, i, n]
            for j in range(i + 1, n):
                total -= work[w, i, j] * work[w, j, n]
            work[w, i, n] = total / work[w, i, i]
            if not wp.isfinite(type(force[w, 0])(work[w, i, n])):
                code = wp.static(int(StatusCode.SINGULAR))
    for i in range(n):
        if code == 0:
            out[w, i] = type(force[w, 0])(work[w, i, n])
        else:
            out[w, i] = type(force[w, 0])(0.0)
    codes[w] = code


def solve(
    runtime: ModelRuntime, matrix: wp.array, force: wp.array
) -> tuple[wp.array, Status]:
    """Allocate generalized force in effort order.

    Args:
        runtime: Bound nominal runtime.
        matrix: Square actuation map.
        force: Generalized forces.

    Returns:
        Allocated efforts and per-world failure status.
    """
    worlds, n = force.shape
    work = wp.empty((worlds, n, n + 1), dtype=wp.float64, device=force.device)
    out = wp.empty_like(force)
    codes = wp.empty(worlds, dtype=wp.int32, device=force.device)
    wp.launch(
        _allocate_kernel,
        dim=worlds,
        inputs=[matrix, force, work],
        outputs=[out, codes],
        device=force.device,
    )
    status = runtime.status()
    status.record(codes, OPERATION_IDS["allocation"])
    return out, status


@wp.kernel
def _valid_kernel(codes: wp.array[int], valid: wp.array[bool]) -> None:
    """Convert diagnostic codes to a validity mask.

    Args:
        codes: First failure by world.
        valid: Continuation mask.

    Returns:
        None. Store successful rows.
    """
    w = wp.tid()
    valid[w] = codes[w] == 0


def valid(status: Status) -> wp.array:
    """Identify successful worlds.

    Args:
        status: Earlier diagnostics.

    Returns:
        Device validity mask.
    """
    mask = wp.empty(status.code.shape, dtype=bool, device=status.code.device)
    wp.launch(
        _valid_kernel,
        dim=mask.size,
        inputs=[status.code],
        outputs=[mask],
        device=mask.device,
    )
    return mask


def store(result: tuple, out: tuple) -> None:
    """Copy closed loop results to caller storage.

    Args:
        result: Plant, memory and optional held command.
        out: Independent buffers of the same layout.

    Returns:
        None. Refresh the destination fields.
    """
    if result[1] != out[1]:
        raise ValueError("Incompatible memory")
    for src, dst in zip(result[::2], out[::2], strict=True):
        if type(src) is not type(dst) or src.runtime is not dst.runtime:
            raise ValueError("Output belongs to another runtime")
        for key, value in src._leaves.items():
            target = dst._leaves[key]
            if value.shape != target.shape:
                raise ValueError("Incompatible output shape")
            wp.copy(target, value)
