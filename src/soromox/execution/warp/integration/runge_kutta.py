# ruff: noqa: UP018
"""Warp combinations of explicit rates."""

from typing import Any

import warp as wp

from ...actuation.queries import StateDerivative
from ...arrays import State
from ...integration.runge_kutta import RK4_WEIGHTS
from ..scheduling import commands as submit
from .cuda.runge_kutta import combine_stage_rates_cuda
from .state_updates import add_rate, destination


@wp.kernel
def _rk4_kernel(
    x: wp.array2d[Any],
    dt: wp.float64,
    a: wp.array2d[Any],
    b: wp.array2d[Any],
    c: wp.array2d[Any],
    d: wp.array2d[Any],
    out: wp.array2d[Any],
) -> None:
    """Apply the classical RK4 weights in one launch per field.

    Args:
        x: Initial field.
        dt: Full step duration in seconds.
        a: First derivative.
        b: Second derivative.
        c: Third derivative.
        d: Fourth derivative.
        out: Independent trial field.

    Returns:
        None. Store the proposed field in caller precision.
    """
    w, j = wp.tid()
    rate = (
        wp.float64(a[w, j])
        + wp.float64(2.0) * (wp.float64(b[w, j]) + wp.float64(c[w, j]))
        + wp.float64(d[w, j])
    ) / wp.float64(6.0)
    out[w, j] = x[w, j] + type(x[w, j])(dt * rate)


def combine(
    state: State,
    dt: float,
    stages: list[StateDerivative],
    weights: tuple[float, ...],
    *,
    elapsed: float,
    out: State | None = None,
) -> State:
    """Compute the stage with model specific widths.

    Args:
        state: Last accepted state.
        dt: Full step duration in seconds.
        stages: Coupled derivatives available so far.
        weights: Coefficients for the current trial or final update.
        elapsed: Time offset from the initial state in seconds.
        out: Private trial state for this stage.

    Returns:
        Trial state in caller precision, reusing out when supplied.
    """
    result = destination(state, out)
    device = state.runtime.device
    if (
        out is not None
        and device.is_cuda
        and submit.is_preparing()
        and device.runtime.tape is None
        and not device.is_capturing
        and all(x.dtype == wp.float64 for x in state._leaves.values())
    ):
        return combine_stage_rates_cuda(state, dt, stages, weights, elapsed, result)
    fields = result._leaves
    for model in state.runtime.groups:
        for name, i in (("v", 1), ("q", 0), ("actuator_state", 2), ("time", 3)):
            key = model, None, name
            x = state._leaves[key]
            y = fields[key]
            if not x.size:
                continue
            if name == "time":
                add_rate(x, x, elapsed, y, clock=True)
                continue
            values = []
            for stage in stages:
                rate = stage[i]
                if isinstance(rate, dict):
                    rate = rate[model]
                values.append(rate)
            if weights == RK4_WEIGHTS:
                # Preserve the single fused launch for the classical weights.
                submit.launch(
                    _rk4_kernel,
                    x.shape,
                    inputs=[x, wp.float64(dt), *values, y],
                    device=x.device,
                )
                continue
            # Accumulate nonzero terms in the private trial buffer. No extra
            # device storage or host reads are required for wider tableaux.
            source = x
            for weight, rate in zip(weights, values, strict=True):
                if weight:
                    add_rate(source, rate, dt * weight, y)
                    source = y
            if source is x:
                submit.copy(y, x)
        if model.spec.root_joint.kind == "free":
            q = fields[model, None, "q"]
            fields[model, None, "q"] = state.runtime._ops.apply_configuration_operation(
                q, q, "normalize", has_free_root=True, out=q
            )
    return result
